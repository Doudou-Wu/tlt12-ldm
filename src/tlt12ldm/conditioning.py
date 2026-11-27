"""Conditioning: factor features, condition dropout and the time/class/factor embedding."""

import math

import torch
import torch.nn as nn

# Factor order, ranges and topology, exactly as in the TLT12 README.
FACTOR_NAMES = (
    "rot_x", "rot_y", "rot_z", "floor_hue", "spot_theta",
    "spot_phi", "spot_hue", "trans_x", "trans_y", "trans_z",
)
FACTOR_LOW = torch.tensor([-math.pi / 8, -math.pi / 8, -math.pi, 0.0, 0.0, 0.0, 0.0, -0.5, -0.5, -0.5])
FACTOR_HIGH = torch.tensor([math.pi / 8, math.pi / 8, math.pi, 1.0, math.pi / 4, 2 * math.pi, 1.0, 0.5, 0.5, 0.5])
CIRCULAR = torch.tensor([False, False, True, True, False, True, True, False, False, False])
BOUNDED = ~CIRCULAR

NUM_FACTORS = 10
NUM_CLASSES = 12
NULL_CLASS = 12 
NUM_OBJECTS = 240            # objects over all splits (ood-test has its own 120)
NULL_OBJECT = NUM_OBJECTS    # extra embedding row for "no object"
OBJECT_DROP_PROB = 0.15                                                 # index of the "no class" embedding
FEATURE_DIM = int(BOUNDED.sum()) + 2 * int(CIRCULAR.sum())      # 6 + 2 * 4 = 14
COND_INPUT_DIM = FEATURE_DIM + NUM_FACTORS                       # 14 + 10 = 24

P_DROP_CLASS = 0.15
P_DROP_ALL_FACTORS = 0.15
P_DROP_EACH_FACTOR = 0.25

REPR_DIM = 256            # RPL z / c / pred dimension
REPR_DROP_PROB = 0.15     # probability of replacing the representation with the null embedding


def factor_features(factors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Map raw factors to the 24-d masked feature vector.

    Bounded factors become 2u - 1, circular factors (sin 2πu, cos 2πu), where u is
    the factor rescaled to [0, 1] by its range. Features of masked-out factors
    are zeroed and the mask itself is appended.

    Args:
        factors: raw factor values of shape [..., 10].
        mask: 1 = factor given, 0 = factor absent, shape [..., 10].

    Returns:
        float32 tensor of shape [..., 24].
    """
    low = FACTOR_LOW.to(factors.device)
    high = FACTOR_HIGH.to(factors.device)
    u = (factors.float() - low) / (high - low)                   # [..., 10] in [0, 1]
    mask = mask.float()

    bounded = (2 * u[..., BOUNDED] - 1) * mask[..., BOUNDED]     # [..., 6]
    angle = 2 * math.pi * u[..., CIRCULAR]                       # [..., 4]
    circ_mask = mask[..., CIRCULAR]
    sin = torch.sin(angle) * circ_mask
    cos = torch.cos(angle) * circ_mask

    return torch.cat([bounded, sin, cos, mask], dim=-1)

def factor_feature_columns() -> list[list[int]]:
    """For each of the 10 factors, its columns in the 14 features: [bounded..., sin..., cos...]."""
    num_bounded, num_circular = int(BOUNDED.sum()), int(CIRCULAR.sum())
    columns, b, c = [], 0, 0
    for k in range(NUM_FACTORS):
        if CIRCULAR[k]:
            columns.append([num_bounded + c, num_bounded + num_circular + c])   # sin, cos
            c += 1
        else:
            columns.append([b])
            b += 1
    return columns


def sample_condition_dropout(
    class_id: torch.Tensor, generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly drop conditions for classifier-free guidance and any-subset conditioning.

    Per sample: the class becomes NULL_CLASS with p = 0.15; all factors are dropped
    with p = 0.15; otherwise each factor is dropped independently with p = 0.25.

    Args:
        class_id: class indices of shape [B].

    Returns:
        (class_id, mask): class indices [B] with some set to NULL_CLASS, and a
        float factor mask [B, 10] (1 = keep).
    """
    b = class_id.shape[0]
    device = class_id.device

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator).to(device)

    drop_class = rand(b) < P_DROP_CLASS
    class_id = torch.where(drop_class, torch.full_like(class_id, NULL_CLASS), class_id)

    drop_all = rand(b, 1) < P_DROP_ALL_FACTORS                   # [B, 1], broadcasts over factors
    drop_each = rand(b, NUM_FACTORS) < P_DROP_EACH_FACTOR        # [B, 10]
    mask = (~(drop_all | drop_each)).float()
    return class_id, mask


def null_condition(batch_size: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Unconditional input: null class and all factor masks 0 (so features are all zeros)."""
    return {
        "class_id": torch.full((batch_size,), NULL_CLASS, dtype=torch.long, device=device),
        "features": torch.zeros(batch_size, COND_INPUT_DIM, device=device),
    }


# def timestep_embedding(t: torch.Tensor, dim: int = 192, max_period: float = 10_000.0) -> torch.Tensor:
#     """Sinusoidal embedding of 1000 * t with geometrically spaced frequencies.

#     Args:
#         t: noise levels in [0, 1], shape [B].

#     Returns:
#         Tensor of shape [B, dim]: cos features followed by sin features.
#     """
#     half = dim // 2
#     freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)  # [half]
#     args = (1000 * t.float())[:, None] * freqs[None, :]                                       # [B, half]
#     return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

def sinusoidal_embedding(positions: torch.Tensor, dim: int, max_period: float = 10_000.0) -> torch.Tensor:
    """Sin/cos features of `positions` at geometrically spaced frequencies.

    Args:
        positions: values to embed, shape [N].

    Returns:
        Tensor of shape [N, dim]: cos features followed by sin features.
    """
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=positions.device) / half)
    args = positions.float()[:, None] * freqs[None, :]                     # [N, half]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def timestep_embedding(t: torch.Tensor, dim: int = 192, max_period: float = 10_000.0) -> torch.Tensor:
    """Sinusoidal embedding of 1000 * t (noise levels t in [0, 1], shape [N])."""
    return sinusoidal_embedding(1000 * t.float(), dim, max_period)


class ConditionEmbedding(nn.Module):
    """Sum of time, class, factor and (optionally) object embeddings, fed to every residual block.

    Args:
        emb_dim: output dimension (768 = 4 * 192 in the guide).
        time_dim: dimension of the sinusoidal time embedding.
        num_objects: if given, also embed object ids (plus one null object); None keeps the
            guide's class + factor conditioning and its checkpoints loadable.
    """

    def __init__(self, emb_dim: int = 768, time_dim: int = 192, num_objects: int | None = None):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        self.class_embedding = nn.Embedding(NUM_CLASSES + 1, emb_dim)   # 12 classes + null
        self.factor_mlp = nn.Sequential(
            nn.Linear(COND_INPUT_DIM, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        self.object_embedding = (
            nn.Embedding(num_objects + 1, emb_dim) if num_objects is not None else None
        )

    def forward(
        self, t: torch.Tensor, class_id: torch.Tensor, features: torch.Tensor,
        object_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            t: noise levels [N].
            class_id: class indices [N] (NULL_CLASS for unconditional).
            features: 24-d factor features [N, 24].
            object_id: object indices [N] (NULL_OBJECT for unconditional); required iff the
                module was built with num_objects.

        Returns:
            Embedding e of shape [N, emb_dim].
        """
        e = (self.time_mlp(timestep_embedding(t, self.time_dim))
             + self.class_embedding(class_id.long()) + self.factor_mlp(features))
        if self.object_embedding is not None:
            if object_id is None:
                raise ValueError("this embedding was built with objects: pass object_id")
            e = e + self.object_embedding(object_id.long())
        return e

def build_condition(
    class_id: torch.Tensor,
    factors: torch.Tensor,
    drop: bool,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Condition dict for the UNet from class ids and raw factors.

    Args:
        class_id: class indices [N].
        factors: raw factor values [N, 10].
        drop: apply condition dropout (training) or keep everything (evaluation).

    Returns:
        {"class_id": [N], "features": [N, 24]}.
    """
    if drop:
        class_id, mask = sample_condition_dropout(class_id, generator)
    else:
        mask = torch.ones_like(factors)
    return {"class_id": class_id, "features": factor_features(factors, mask)}


def class_only_condition(class_id: torch.Tensor) -> dict[str, torch.Tensor]:
    """Condition on the class only: all factor masks 0, so the factor features are zeros."""
    features = torch.zeros(len(class_id), COND_INPUT_DIM, device=class_id.device)
    return {"class_id": class_id.long(), "features": features}


def clip_condition_with_mask(
    class_id: torch.Tensor, factors: torch.Tensor, mask: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Flat clip condition from class ids [B], factor trajectories [B, T, 10] and a per-clip mask [B, 10]."""
    b, num_frames = factors.shape[:2]
    mask = mask[:, None, :].expand(b, num_frames, NUM_FACTORS)            # shared by all frames
    features = factor_features(factors, mask)                              # [B, T, 24]
    return {"class_id": class_id.repeat_interleave(num_frames), "features": features.flatten(0, 1)}


def build_clip_condition(
    class_id: torch.Tensor,
    factors: torch.Tensor,
    drop: bool,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Condition for clips: per-frame factor trajectories, one class and one factor mask per clip.

    Args:
        class_id: class indices [B].
        factors: raw factor trajectories [B, T, 10].
        drop: apply condition dropout (once per clip) or keep everything.

    Returns:
        Flat condition for B*T frames: {"class_id": [B*T], "features": [B*T, 24]}.
    """
    if drop:
        class_id, mask = sample_condition_dropout(class_id, generator)
    else:
        mask = torch.ones(factors.shape[0], NUM_FACTORS, device=factors.device)
    return clip_condition_with_mask(class_id, factors, mask)


class RepresentationEmbedding(nn.Module):
    """Sum of time and representation embeddings, fed to every residual block.

    The representation is standardised inside the module with per-dimension statistics held as
    buffers, so they are saved and loaded with the model. Dropped conditions use a learned null
    embedding instead of the representation embedding.

    Args:
        rep_dim: representation dimension.
        emb_dim: output dimension.
        time_dim: dimension of the sinusoidal time embedding.
    """

    def __init__(self, rep_dim: int = REPR_DIM, emb_dim: int = 768, time_dim: int = 192):
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        self.rep_mlp = nn.Sequential(
            nn.Linear(rep_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        nn.init.zeros_(self.rep_mlp[-1].weight)      # the condition starts with no effect
        nn.init.zeros_(self.rep_mlp[-1].bias)
        self.null_embedding = nn.Parameter(torch.zeros(emb_dim))
        self.register_buffer("rep_mean", torch.zeros(rep_dim))
        self.register_buffer("rep_std", torch.ones(rep_dim))

    @torch.no_grad()
    def set_statistics(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Store per-dimension train statistics of the representation."""
        self.rep_mean.copy_(mean)
        self.rep_std.copy_(std.clamp_min(1e-6))

    def forward(self, t: torch.Tensor, representation: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: noise levels [N].
            representation: raw representations [N, rep_dim].
            keep: [N] bool, False where the condition is dropped.

        Returns:
            Embedding e of shape [N, emb_dim].
        """
        e_time = self.time_mlp(timestep_embedding(t, self.time_dim))
        r = (representation.float() - self.rep_mean) / self.rep_std
        e_rep = torch.where(keep[:, None], self.rep_mlp(r), self.null_embedding)
        return e_time + e_rep


def representation_condition(
    representation: torch.Tensor, drop: bool, generator: torch.Generator | None = None
) -> dict[str, torch.Tensor]:
    """Condition dict for a RepresentationEmbedding UNet.

    Args:
        representation: raw representations [N, rep_dim].
        drop: replace each condition by the null embedding with probability REPR_DROP_PROB (training).

    Returns:
        {"representation": [N, rep_dim], "keep": [N] bool}.
    """
    n, device = len(representation), representation.device
    if drop:
        keep = (torch.rand(n, generator=generator) >= REPR_DROP_PROB).to(device)
    else:
        keep = torch.ones(n, dtype=torch.bool, device=device)
    return {"representation": representation, "keep": keep}


def null_representation_condition(
    n: int, device: torch.device | str, rep_dim: int = REPR_DIM
) -> dict[str, torch.Tensor]:
    """Unconditional input for classifier-free guidance: every condition dropped."""
    return {
        "representation": torch.zeros(n, rep_dim, device=device),
        "keep": torch.zeros(n, dtype=torch.bool, device=device),
    }


def add_object_condition(
    cond: dict[str, torch.Tensor], object_id: torch.Tensor, drop: bool,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Class + factor condition plus object ids.

    With drop, each object is replaced by NULL_OBJECT with probability OBJECT_DROP_PROB, and
    always when its class is dropped (the object id would reveal the class).
    """
    if drop:
        dropped = (torch.rand(len(object_id), generator=generator) < OBJECT_DROP_PROB).to(object_id.device)
        dropped |= cond["class_id"] == NULL_CLASS
        object_id = torch.where(dropped, torch.full_like(object_id, NULL_OBJECT), object_id)
    return {**cond, "object_id": object_id}


def null_object_condition(n: int, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Unconditional input for a model with object conditioning."""
    return {**null_condition(n, device),
            "object_id": torch.full((n,), NULL_OBJECT, dtype=torch.long, device=device)}