from typing import Literal, Tuple, Union

import torch.nn as nn

from src.models.deeponet import DeepONet1D, DeepONet2D
from src.models.fno import FNO1D, FNO2D
from src.models.gnot import GNOT1D, GNOT2D
from src.models.deeponet_wrapper import DeepONetDarcyWrapper, DeepONetWrapper

ModelType = Literal["FNO", "DeepONet", "GNOT"]
ProblemType = Literal["burgers", "darcy"]


def build_model(
    model_type: ModelType,
    problem: ProblemType = "burgers",
    resolution: Union[int, Tuple[int, int]] = 1024,
) -> nn.Module:
    if problem == "burgers":
        if not isinstance(resolution, int):
            raise ValueError("Burgers resolution must be an int.")
        return _build_burgers_model(model_type, resolution)

    if problem == "darcy":
        if isinstance(resolution, int):
            height = width = resolution
        else:
            height, width = resolution
        return _build_darcy_model(model_type, height, width)

    raise ValueError(f"Unknown problem type: {problem}")


def _build_burgers_model(model_type: ModelType, resolution: int) -> nn.Module:
    if model_type == "FNO":
        return FNO1D(modes=16, width=64, in_ch=1, out_ch=1)
    if model_type == "DeepONet":
        return DeepONetWrapper(
            DeepONet1D(branch_dim=resolution, hidden=128, depth=3),
            resolution=resolution,
        )
    if model_type == "GNOT":
        return GNOT1D(in_channels=1, out_channels=1, width=64, n_latents=64)

    raise ValueError(f"Unknown model type: {model_type}")


def _build_darcy_model(model_type: ModelType, height: int, width: int) -> nn.Module:
    if model_type == "FNO":
        return FNO2D(in_ch=1, out_ch=1, width=96, modes=12, depth=4)
    if model_type == "DeepONet":
        return DeepONetDarcyWrapper(
            DeepONet2D(branch_dim=height * width, trunk_dim=2, hidden=128, depth=3),
            height=height,
            width=width,
        )
    if model_type == "GNOT":
        return GNOT2D(
            in_channels=1,
            out_channels=1,
            width=64,
            latent_dim=64,
            n_latents=64,
            depth=4,
            heads=4,
        )

    raise ValueError(f"Unknown model type: {model_type}")
