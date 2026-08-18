import copy
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.utils import unpack_batch


def fine_tune(
    model: nn.Module,
    optimizer: Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    lr: float,
    device: torch.device,
) -> Tuple[nn.Module, dict, float]:
    model.train()
    train_loss = 0.0

    for batch in train_loader:
        inputs, targets = unpack_batch(batch, device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    return model, copy.deepcopy(model.state_dict()), train_loss / len(train_loader)
