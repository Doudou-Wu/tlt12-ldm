"""Frozen RPL model (fmi-basel/recurrent-predictive-learning) as a feature extractor for TLT12.

The architecture must match the checkpoint exactly; the values below are the TLT12
defaults from bash_scripts/tlt12.sh of the RPL repository.
"""

import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from repl.networks.networks import FlattenConv
from repl.networks.repl import RePLModel
from repl.networks.utils import prepare_model

RPL_INPUT_SIZE = 64
REPR_DIM = 256
OUTPUT_NAMES = ("z", "c", "pred")          # order of RePLModel.forward's outputs


def build_rpl_model() -> RePLModel:
    """RPL network with the TLT12 architecture (encoder, LSTM integrator, MLP predictor)."""
    model = prepare_model(
        encoder_kind="resnet", integrator_kind="lstm", predictor_kind="mlp",
        input_size=RPL_INPUT_SIZE, n_in_channels=3,
        enc_dim=REPR_DIM, ctx_dim=REPR_DIM,
        pred_n_hidden_layers=1, pred_hidden_dim=1024, pred_steps=2, prediction_target="enc",
        use_bn_enc=True, enc_n_layers=4,
        resnet_n_channels=[32, 64, 128, 256], resnet_n_blocks=[2, 2, 2, 2],
        resnet_pool=[0, 1, 1, 1], resnet_stem_kernel_size=3,
        postprocess=FlattenConv(), flatten_enc_output=True,
    )
    # Upstream EncoderNetwork has a mutable default argument (backbone=nn.Sequential()), so all
    # encoders built in one process share a single backbone. Give this model its own copy.
    model.encoder = copy.deepcopy(model.encoder)
    return model


def load_rpl(path: Path, device: torch.device | str) -> RePLModel:
    """Load a trained RPL checkpoint, frozen and in eval mode (BatchNorm uses running statistics)."""
    model = build_rpl_model()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    model.requires_grad_(False)
    return model.to(device)


def to_rpl_input(frames: torch.Tensor) -> torch.Tensor:
    """Resize frames like RPL training: bilinear, no antialiasing (torchvision 0.15 default).

    Args:
        frames: [B, T, 3, H, W] with values in [0, 1].

    Returns:
        [B, T, 3, 64, 64].
    """
    b, t = frames.shape[:2]
    x = F.interpolate(frames.flatten(0, 1).float(), size=(RPL_INPUT_SIZE, RPL_INPUT_SIZE),
                      mode="bilinear", align_corners=False, antialias=False)
    return x.view(b, t, *x.shape[1:])


@torch.no_grad()
def rpl_representations(model: RePLModel, frames: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run RPL on whole sequences (the LSTM starts from zero state for every sequence).

    Args:
        model: frozen model from `load_rpl`.
        frames: [B, T, 3, H, W] with values in [0, 1].

    Returns:
        {"z": encoder embeddings, "c": integrator states, "pred": predictions}, each [B, T, 256] float32.
    """
    device = next(model.parameters()).device
    outputs = model(to_rpl_input(frames.to(device)))
    return {name: out.float() for name, out in zip(OUTPUT_NAMES, outputs)}