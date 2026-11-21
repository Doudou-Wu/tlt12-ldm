"""Stage 2: fine-tune the sequence model on clips, jointly with the frame loss.

torchrun --standalone --nproc_per_node=2 scripts/train_clip.py --config configs/clip.yaml [--resume]
"""

import argparse
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.utils import save_image

from tlt12ldm.conditioning import build_clip_condition, build_condition, null_condition
from tlt12ldm.data import CodeBank
from tlt12ldm.diffusion import clip_diffusion_loss, ddim_sample, diffusion_loss
from tlt12ldm.distributed import all_reduce_mean, barrier, cleanup_distributed, no_sync, setup_distributed
from tlt12ldm.ema import EMA
from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae
from tlt12ldm.training import ClipTrainConfig, learning_rate, load_checkpoint, save_checkpoint
from tlt12ldm.unet import UNet, count_parameters, load_frame_weights

NUM_PREVIEW_CLIPS = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the clip model (stage 2).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt")
    return parser.parse_args()


class ClipPreviewer:
    """Real vs. generated 16-frame clips with the same class and factor trajectory. Rank 0 only."""

    def __init__(self, config: ClipTrainConfig, mean: torch.Tensor, std: torch.Tensor, device):
        self.device, self.mean, self.std = device, mean, std
        self.clip_len = config.clip_len
        self.vae = load_vae(device)
        val = torch.load(config.val_codes)
        n, length = NUM_PREVIEW_CLIPS, config.clip_len
        self.cond = build_clip_condition(
            val["class_id"][:n].to(device), val["factors"][:n, :length].to(device), drop=False
        )
        self.real = decode_codes(self.vae, val["codes"][:n, :length].flatten(0, 1).float())

    @torch.no_grad()
    def save(self, model, path: Path) -> None:
        n = NUM_PREVIEW_CLIPS * self.clip_len
        codes = ddim_sample(
            model, self.cond, null_condition(n, self.device), shape=(n, 4, 16, 16),
            num_steps=50, guidance=2.0, generator=torch.Generator().manual_seed(0),
            device=self.device, num_frames=self.clip_len,
        )
        fake = decode_codes(self.vae, denormalize_codes(codes, self.mean, self.std))
        rows = []
        for c in range(NUM_PREVIEW_CLIPS):                      # real clip, then generated clip
            frames = slice(c * self.clip_len, (c + 1) * self.clip_len)
            rows += [self.real[frames], fake[frames]]
        save_image(torch.cat(rows), path, nrow=self.clip_len)


def main() -> None:
    args = parse_args()
    config = ClipTrainConfig.from_yaml(args.config)
    world = setup_distributed()
    out_dir = Path(config.out_dir)

    for total in (config.clips_per_step, config.frames_per_step, config.frames_per_step_late):
        if total % world.world_size != 0:
            raise ValueError(f"{total} is not divisible by {world.world_size} GPUs")
    clips_per_gpu = config.clips_per_step // world.world_size

    if world.is_main:
        (out_dir / "samples").mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.yaml", "w") as f:
            yaml.safe_dump(asdict(config), f)

    # Sequence model initialised from the frame model's EMA weights; new layers stay zero.
    torch.manual_seed(config.seed)
    model = UNet(temporal=True).to(world.device)
    frame_state = torch.load(config.init_from, map_location=world.device)
    load_frame_weights(model, frame_state["ema"]["model"])
    del frame_state
    ema = EMA(model) if world.is_main else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    start_step = 0
    last_path = out_dir / "last.pt"
    if args.resume and last_path.exists():
        start_step = load_checkpoint(last_path, model, ema, optimizer, scaler, world.device)
    if world.is_main:
        print(f"{count_parameters(model) / 1e6:.2f}M parameters, {world.world_size} GPU(s), "
              f"{clips_per_gpu} clips per GPU, starting at step {start_step}", flush=True)

    train_model = DDP(model, device_ids=[world.local_rank]) if world.world_size > 1 else model

    bank = CodeBank(Path(config.codes), Path(config.stats), world.device)
    seed = config.seed + 1000 * world.rank + start_step
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    previewer = ClipPreviewer(config, bank.mean, bank.std, world.device) if world.is_main else None
    if world.is_main and start_step == 0:
        previewer.save(ema.model, out_dir / "samples" / "step_000000.png")   # = frame model, frame by frame

    log_path = out_dir / "log.csv"
    if world.is_main and not log_path.exists():
        log_path.write_text("step,loss,loss_clip,loss_frame,grad_norm,lr,steps_per_sec\n")

    tic = time.time()
    for step in range(start_step, config.steps):
        lr = learning_rate(step, config.lr, config.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        frames_total = config.frames_per_step if step < config.frame_switch_step else config.frames_per_step_late
        optimizer.zero_grad(set_to_none=True)

        # 1. Frame loss first, without gradient sync (temporal layers are unused at T = 1).
        x_f, cls_f, fac_f = bank.sample_frames(frames_total // world.world_size, generator)
        cond_f = build_condition(cls_f, fac_f, drop=True, generator=generator)
        with no_sync(train_model):
            with torch.autocast("cuda", dtype=torch.float16):
                loss_frame = diffusion_loss(train_model, x_f, cond_f)
            scaler.scale(config.frame_loss_weight * loss_frame).backward()

        # 2. Clip loss last: uses every parameter, and its backward syncs the accumulated gradients.
        x_c, cls_c, fac_c = bank.sample_clips(clips_per_gpu, config.clip_len, generator)
        cond_c = build_clip_condition(cls_c, fac_c, drop=True, generator=generator)
        with torch.autocast("cuda", dtype=torch.float16):
            loss_clip = clip_diffusion_loss(train_model, x_c, cond_c, config.p_context)
        scaler.scale(loss_clip).backward()

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if world.is_main:
            ema.update(model)

        done = step + 1
        if done % config.log_every == 0:
            losses = torch.stack([loss_clip.detach(), loss_frame.detach()])
            mean_clip, mean_frame = all_reduce_mean(losses, world).tolist()          # every rank
            if world.is_main:
                total = mean_clip + config.frame_loss_weight * mean_frame
                speed = config.log_every / (time.time() - tic)
                eta_h = (config.steps - done) / speed / 3600
                print(f"step {done:>6}  loss {total:.4f}  clip {mean_clip:.4f}  frame {mean_frame:.4f}  "
                      f"grad {grad_norm.item():.3f}  lr {lr:.2e}  {speed:.2f} it/s  eta {eta_h:.1f} h",
                      flush=True)
                with open(log_path, "a") as f:
                    f.write(f"{done},{total:.6f},{mean_clip:.6f},{mean_frame:.6f},"
                            f"{grad_norm.item():.6f},{lr:.6e},{speed:.3f}\n")
            tic = time.time()

        if world.is_main and done % config.sample_every == 0:
            previewer.save(ema.model, out_dir / "samples" / f"step_{done:06d}.png")

        if world.is_main and done % config.ckpt_every == 0:
            save_checkpoint(last_path, done, model, ema, optimizer, scaler, config)
            if done % config.keep_every == 0:
                shutil.copy(last_path, out_dir / f"step_{done:06d}.pt")

    barrier(world)
    cleanup_distributed(world)


if __name__ == "__main__":
    main()