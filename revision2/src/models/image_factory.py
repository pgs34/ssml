from typing import Literal

import torch.nn as nn

from src.datasets.cifar import CIFARDatasetName
from src.models.cifar import CNNCIFAR10, CNNCIFAR100, MLPCIFAR10, MLPCIFAR100

ImageModelType = Literal["CNN", "MLP"]


def build_image_model(dataset_name: CIFARDatasetName, model_type: ImageModelType) -> nn.Module:
    if dataset_name == "cifar10":
        if model_type == "CNN":
            return CNNCIFAR10()
        if model_type == "MLP":
            return MLPCIFAR10()

    if dataset_name == "cifar100":
        if model_type == "CNN":
            return CNNCIFAR100()
        if model_type == "MLP":
            return MLPCIFAR100()

    raise ValueError(f"Unsupported image model: dataset={dataset_name}, model={model_type}")
