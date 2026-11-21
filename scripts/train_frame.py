"""Stage 1: train the conditional frame model on pre-encoded TLT12 codes.

One GPU:   torchrun --standalone --nproc_per_node=1 scripts/train_frame.py --config configs/frame.yaml
Two GPUs:  torchrun --standalone --nproc_per_node=2 scripts/train_frame.py --config configs/frame.yaml
Add --resume to continue from <out_dir>/last.pt if it exists.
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

from tlt12ldm.conditioning import build_condition, null_condition
from tlt12ldm.data import CodeBank
from tlt12ldm.diffusion import ddim_sample, diffusion_loss
from tlt12ldm.distributed import DistInfo, all_reduce_mean, barrier, cleanup_distributed, setup_distributed
from tlt12ldm.ema import EMA
from tlt12ldm.latents import decode_codes, denormalize_codes, load_vae
from tlt12ldm.training import FrameTrainConfig, learning_rate, load_checkpoint, save_checkpoint
from tlt12ldm.unet import UNet, count_parameters

NUM_PREVIEW = 8
KEEP_EVERY = 20_000      # keep a permanent checkpoint at these steps (guide reports FID every 20k)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the frame model (stage 1).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue from <out_dir>/last.pt")
    return parser.parse_args()


# def save_checkpoint(path: Path, step: int, model, ema, optimizer, scaler, config) -> None:
#     """Write the full training state atomically (temp file, then rename)."""
#     state = {
#         "step": step,
#         "model": model.state_dict(),
#         "ema": ema.state_dict(),
#         "optimizer": optimizer.state_dict(),
#         "scaler": scaler.state_dict(),
#         "config": asdict(config),
#     }
#     tmp = path.with_suffix(".tmp")
#     torch.save(state, tmp)
#     tmp.replace(path)


# def load_checkpoint(path: Path, model, ema, optimizer, scaler, device) -> int:
#     """Restore the training state; returns the step to continue from."""
#     state = torch.load(path, map_location=device)
#     model.load_state_dict(state["model"])
#     optimizer.load_state_dict(state["optimizer"])
#     scaler.load_state_dict(state["scaler"])
#     if ema is not None:
#         ema.load_state_dict(state["ema"])
#     return state["step"]


class Previewer:
    """Generates the same fixed preview (real frames vs. samples) at every call. Rank 0 only."""

    def __init__(self, config: FrameTrainConfig, mean: torch.Tensor, std: torch.Tensor, device):
        self.device = device
        self.mean, self.std = mean, std
        self.vae = load_vae(device)
        val = torch.load(config.val_codes)
        self.cond = build_condition(
            val["class_id"][:NUM_PREVIEW].to(device),
            val["factors"][:NUM_PREVIEW, 0].to(device),
            drop=False,
        )
        self.real = decode_codes(self.vae, val["codes"][:NUM_PREVIEW, 0].float())

    @torch.no_grad()
    def save(self, model, path: Path) -> None:
        codes = ddim_sample(
            model, self.cond, null_condition(NUM_PREVIEW, self.device),
            shape=(NUM_PREVIEW, 4, 16, 16), num_steps=50, guidance=2.0,
            generator=torch.Generator().manual_seed(0), device=self.device,
        )
        images = decode_codes(self.vae, denormalize_codes(codes, self.mean, self.std))
        save_image(torch.cat([self.real, images]), path, nrow=NUM_PREVIEW)


def main() -> None:
    args = parse_args()
    config = FrameTrainConfig.from_yaml(args.config)
    world = setup_distributed()
    out_dir = Path(config.out_dir)

    if config.batch_size % world.world_size != 0:
        raise ValueError(f"batch_size {config.batch_size} not divisible by {world.world_size} GPUs")
    per_gpu_batch = config.batch_size // world.world_size

    if world.is_main:
        (out_dir / "samples").mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.yaml", "w") as f:
            yaml.safe_dump(asdict(config), f)

    # Model, EMA (rank 0 only), optimizer, scaler.
    torch.manual_seed(config.seed)
    model = UNet().to(world.device)
    ema = EMA(model) if world.is_main else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda")

    start_step = 0
    last_path = out_dir / "last.pt"
    if args.resume and last_path.exists():
        start_step = load_checkpoint(last_path, model, ema, optimizer, scaler, world.device)
    if world.is_main:
        print(f"{count_parameters(model) / 1e6:.2f}M parameters, {world.world_size} GPU(s), "
              f"{per_gpu_batch} frames per GPU, starting at step {start_step}", flush=True)

    train_model = DDP(model, device_ids=[world.local_rank]) if world.world_size > 1 else model

    # Data and randomness: different stream per rank, and a fresh one after resuming.
    bank = CodeBank(Path(config.codes), Path(config.stats), world.device)
    seed = config.seed + 1000 * world.rank + start_step
    torch.manual_seed(seed)                                   # t and noise inside diffusion_loss
    generator = torch.Generator().manual_seed(seed)           # batch indices and condition dropout
    previewer = Previewer(config, bank.mean, bank.std, world.device) if world.is_main else None

    log_path = out_dir / "log.csv"
    if world.is_main and not log_path.exists():
        log_path.write_text("step,loss,grad_norm,lr,steps_per_sec\n")

    tic = time.time()
    for step in range(start_step, config.steps):
        lr = learning_rate(step, config.lr, config.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, class_id, factors = bank.sample_frames(per_gpu_batch, generator)
        cond = build_condition(class_id, factors, drop=True, generator=generator)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = diffusion_loss(train_model, x, cond)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()                          # DDP averages gradients here
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if world.is_main:
            ema.update(model)

        done = step + 1
        if done % config.log_every == 0:
            mean_loss = all_reduce_mean(loss.detach(), world).item()      # every rank calls this
            if world.is_main:
                speed = config.log_every / (time.time() - tic)
                eta_h = (config.steps - done) / speed / 3600
                print(f"step {done:>6}  loss {mean_loss:.4f}  grad {grad_norm.item():.3f}  "
                      f"lr {lr:.2e}  {speed:.2f} it/s  eta {eta_h:.1f} h", flush=True)
                with open(log_path, "a") as f:
                    f.write(f"{done},{mean_loss:.6f},{grad_norm.item():.6f},{lr:.6e},{speed:.3f}\n")
            tic = time.time()

        if world.is_main and done % config.sample_every == 0:
            previewer.save(ema.model, out_dir / "samples" / f"step_{done:06d}.png")

        if world.is_main and done % config.ckpt_every == 0:
            save_checkpoint(last_path, done, model, ema, optimizer, scaler, config)
            if done % KEEP_EVERY == 0:
                shutil.copy(last_path, out_dir / f"step_{done:06d}.pt")

    barrier(world)
    cleanup_distributed(world)


if __name__ == "__main__":
    main()