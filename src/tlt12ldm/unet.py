"""Frame UNet for 4x16x16 VAE codes (guide section 5, about 66M parameters)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from tlt12ldm.conditioning import ConditionEmbedding, sinusoidal_embedding

NUM_GROUPS = 32


def zero_init(module: nn.Module) -> nn.Module:
    """Set all weights and biases of a layer to zero and return it."""
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class ResBlock(nn.Module):
    """GN -> SiLU -> conv3x3 -> AdaGN(emb) -> SiLU -> dropout -> conv3x3, plus a skip connection.

    The second conv is zero-initialised, so with in_ch == out_ch the block starts as the identity.
    """

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(NUM_GROUPS, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, 2 * out_ch)
        self.norm2 = nn.GroupNorm(NUM_GROUPS, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_init(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: features [N, in_ch, H, W].
            emb: condition embedding [N, emb_dim].

        Returns:
            Features [N, out_ch, H, W].
        """
        x = self.conv1(F.silu(self.norm1(h)))
        gamma, beta = self.emb_proj(F.silu(emb)).chunk(2, dim=1)          # [N, out_ch] each
        x = self.norm2(x) * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        x = self.conv2(self.dropout(F.silu(x)))
        return self.skip(h) + x


class SpatialAttention(nn.Module):
    """GN -> 1x1 qkv -> multi-head self-attention over H*W positions -> 1x1 out, added residually."""

    def __init__(self, channels: int, head_dim: int = 64):
        super().__init__()
        if channels % head_dim != 0:
            raise ValueError(f"channels {channels} not divisible by head_dim {head_dim}")
        self.num_heads = channels // head_dim
        self.norm = nn.GroupNorm(NUM_GROUPS, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj_out = zero_init(nn.Conv2d(channels, channels, 1))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        n, c, height, width = h.shape
        head_dim = c // self.num_heads
        qkv = self.qkv(self.norm(h))                                        # [N, 3C, H, W]
        qkv = qkv.reshape(n, 3, self.num_heads, head_dim, height * width)   # [N, 3, heads, d, L]
        q, k, v = qkv.permute(1, 0, 2, 4, 3).unbind(0)                      # each [N, heads, L, d]
        out = F.scaled_dot_product_attention(q, k, v)                       # [N, heads, L, d]
        out = out.permute(0, 1, 3, 2).reshape(n, c, height, width)
        return h + self.proj_out(out)


class TemporalAttention(nn.Module):
    """Attention across the frames of each clip, added residually.

    Input is a flat batch [B*T, C, H, W] with the frames of a clip contiguous.
    space_time=False: each spatial position attends over its T frames (sequence length T).
    space_time=True:  each clip is one sequence of T*H*W tokens, so features can follow motion.
    Skipped when T == 1; the output projection is zero-initialised, so it starts as the identity.
    """

    def __init__(self, channels: int, head_dim: int = 64, space_time: bool = False):
        super().__init__()
        if channels % head_dim != 0:
            raise ValueError(f"channels {channels} not divisible by head_dim {head_dim}")
        self.num_heads = channels // head_dim
        self.space_time = space_time
        self.norm = nn.GroupNorm(NUM_GROUPS, channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj_out = zero_init(nn.Linear(channels, channels))

    def _attend(self, tokens: torch.Tensor) -> torch.Tensor:
        """Multi-head self-attention on [S, L, C] (S independent sequences of length L)."""
        s, length, c = tokens.shape
        qkv = self.qkv(tokens).reshape(s, length, 3, self.num_heads, c // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)               # each [S, heads, L, d]
        out = F.scaled_dot_product_attention(q, k, v)                # [S, heads, L, d]
        return self.proj_out(out.transpose(1, 2).reshape(s, length, c))

    def forward(self, h: torch.Tensor, num_frames: int) -> torch.Tensor:
        if num_frames == 1:
            return h
        bt, c, height, width = h.shape
        b = bt // num_frames

        x = self.norm(h).reshape(b, num_frames, c, height, width)                # [B, T, C, H, W]
        frame_idx = torch.arange(num_frames, device=h.device)
        x = x + sinusoidal_embedding(frame_idx, c).to(x.dtype)[None, :, :, None, None]
        x = x.permute(0, 3, 4, 1, 2)                                             # [B, H, W, T, C]

        if self.space_time:
            out = self._attend(x.reshape(b, height * width * num_frames, c))     # one sequence per clip
        else:
            out = self._attend(x.reshape(b * height * width, num_frames, c))     # one per position

        out = out.reshape(b, height, width, num_frames, c).permute(0, 3, 4, 1, 2)  # [B, T, C, H, W]
        return h + out.reshape(bt, c, height, width)


class ResAttnBlock(nn.Module):
    """A ResBlock, then optional temporal attention, then optional spatial attention."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float,
                 use_attention: bool, head_dim: int, temporal: bool = False, space_time: bool = False):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, emb_dim, dropout)
        self.temporal = TemporalAttention(out_ch, head_dim, space_time) if temporal else None
        self.attn = SpatialAttention(out_ch, head_dim) if use_attention else None

    def forward(self, h: torch.Tensor, emb: torch.Tensor, num_frames: int = 1) -> torch.Tensor:
        h = self.res(h, emb)
        if self.temporal is not None:
            h = self.temporal(h, num_frames)
        if self.attn is not None:
            h = self.attn(h)
        return h


class Downsample(nn.Module):
    """3x3 conv with stride 2."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.conv(h)


class Upsample(nn.Module):
    """Nearest-neighbour x2, then 3x3 conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(h, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """Conditional frame UNet predicting v from (z_t, t, cond).

    Defaults follow the guide: base 192 channels, multipliers (1, 2, 2) at
    resolutions 16/8/4, 2 res blocks down and 3 up, attention at 8x8 and 4x4.
    """

    def __init__(
        self,
        in_channels: int = 4,
        base_channels: int = 192,
        channel_mult: tuple[int, ...] = (1, 2, 2),
        num_res_blocks: int = 2,
        attention_levels: tuple[int, ...] = (1, 2),
        head_dim: int = 64,
        emb_dim: int = 768,
        dropout: float = 0.1,
        temporal: bool = False,
        space_time_levels: tuple[int, ...] = (1, 2),
        cond_embedding: nn.Module | None = None,
    ):
        super().__init__()
        self.temporal = temporal
        # Default: class + factor conditioning. Any module taking (t, **cond) -> [N, emb_dim] works.
        self.cond_embedding = (
            cond_embedding if cond_embedding is not None
            else ConditionEmbedding(emb_dim, time_dim=emb_dim // 4)
        )
        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        # Clean context frames: [code, indicator] -> base channels, added after the input conv.
        self.context_conv = (
            zero_init(nn.Conv2d(in_channels + 1, base_channels, 3, padding=1)) if temporal else None
        )

        def block(in_ch: int, out_ch: int, level: int) -> ResAttnBlock:
            return ResAttnBlock(in_ch, out_ch, emb_dim, dropout, level in attention_levels, head_dim,
                                temporal=temporal, space_time=level in space_time_levels)

        # Down path: remember the channel count of every tensor pushed to the skip stack.
        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        ch = base_channels
        skip_channels = [ch]
        for level, mult in enumerate(channel_mult):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(block(ch, base_channels * mult, level))
                ch = base_channels * mult
                skip_channels.append(ch)
            self.down_blocks.append(blocks)
            if level < len(channel_mult) - 1:
                self.downsamplers.append(Downsample(ch))
                skip_channels.append(ch)

        # Middle block at the lowest resolution.
        mid_space_time = (len(channel_mult) - 1) in space_time_levels
        self.mid_res1 = ResBlock(ch, ch, emb_dim, dropout)
        self.mid_temporal1 = TemporalAttention(ch, head_dim, mid_space_time) if temporal else None
        self.mid_attn = SpatialAttention(ch, head_dim)
        self.mid_res2 = ResBlock(ch, ch, emb_dim, dropout)
        self.mid_temporal2 = TemporalAttention(ch, head_dim, mid_space_time) if temporal else None

        # Up path: one extra block per level, each consuming one skip.
        self.up_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mult))):
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                blocks.append(block(ch + skip_channels.pop(), base_channels * mult, level))
                ch = base_channels * mult
            self.up_blocks.append(blocks)
            if level > 0:
                self.upsamplers.append(Upsample(ch))

        self.out = nn.Sequential(
            nn.GroupNorm(NUM_GROUPS, ch),
            nn.SiLU(),
            zero_init(nn.Conv2d(ch, in_channels, 3, padding=1)),
        )

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        cond: dict[str, torch.Tensor],
        num_frames: int = 1,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            z: noisy normalised codes [N, 4, 16, 16] with N = B * num_frames, clip frames contiguous.
            t: noise levels [N] (0 for clean context frames).
            cond: {"class_id": [N], "features": [N, 24]}.
            num_frames: frames per clip T; 1 = frame mode, temporal layers are skipped.
            context_mask: [N] bool, True for clean context frames (sequence model only).

        Returns:
            Predicted v of shape [N, 4, 16, 16].
        """
        if z.shape[0] % num_frames != 0:
            raise ValueError(f"batch {z.shape[0]} is not a multiple of num_frames {num_frames}")
        emb = self.cond_embedding(t, **cond)

        h = self.input_conv(z)
        if context_mask is not None:
            if self.context_conv is None:
                raise ValueError("context frames need a model built with temporal=True")
            m = context_mask.to(z.dtype)[:, None, None, None].expand(-1, 1, *z.shape[2:])
            h = h + self.context_conv(torch.cat([z * m, m], dim=1))

        skips = [h]
        for level, blocks in enumerate(self.down_blocks):
            for blk in blocks:
                h = blk(h, emb, num_frames)
                skips.append(h)
            if level < len(self.downsamplers):
                h = self.downsamplers[level](h)
                skips.append(h)

        h = self.mid_res1(h, emb)
        if self.mid_temporal1 is not None:
            h = self.mid_temporal1(h, num_frames)
        h = self.mid_attn(h)
        h = self.mid_res2(h, emb)
        if self.mid_temporal2 is not None:
            h = self.mid_temporal2(h, num_frames)

        for level, blocks in enumerate(self.up_blocks):
            for blk in blocks:
                h = blk(torch.cat([h, skips.pop()], dim=1), emb, num_frames)
            if level < len(self.upsamplers):
                h = self.upsamplers[level](h)

        return self.out(h)


def count_parameters(model: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_frame_weights(model: UNet, frame_state: dict) -> None:
    """Load a frame-model state dict into a (temporal) UNet.

    Every parameter of the frame model must be used, and the only parameters left
    untouched must be the new temporal / context layers. Raises otherwise.
    """
    result = model.load_state_dict(frame_state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"unexpected keys: {result.unexpected_keys[:5]} ...")
    new_layer_markers = ("temporal", "context_conv")
    wrong = [k for k in result.missing_keys if not any(m in k for m in new_layer_markers)]
    if wrong:
        raise ValueError(f"frame weights missing for non-temporal layers: {wrong[:5]} ...")