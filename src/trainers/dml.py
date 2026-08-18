import copy
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.utils import unpack_batch


def dml(
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    criterion: nn.Module,
    distillation_loss_fn: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    alpha: float = 0.5,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float]:
    model1.train()
    model2.train()
    train_loss1 = 0.0
    train_loss2 = 0.0

    for batch in train_loader:
        inputs, targets = unpack_batch(batch, device)

        optimizer1.zero_grad()
        optimizer2.zero_grad()

        outputs1 = model1(inputs)
        outputs2 = model2(inputs)

        loss1_sup = criterion(outputs1, targets)
        loss2_sup = criterion(outputs2, targets)
        loss1_dist = distillation_loss_fn(outputs1, outputs2.detach())
        loss2_dist = distillation_loss_fn(outputs2, outputs1.detach())

        loss1 = loss1_sup + alpha * loss1_dist
        loss2 = loss2_sup + alpha * loss2_dist

        loss1.backward()
        loss2.backward()
        optimizer1.step()
        optimizer2.step()

        train_loss1 += loss1.item()
        train_loss2 += loss2.item()

    n_batches = len(train_loader)
    return (
        model1,
        model2,
        copy.deepcopy(model1.state_dict()),
        copy.deepcopy(model2.state_dict()),
        train_loss1 / n_batches,
        train_loss2 / n_batches,
    )
