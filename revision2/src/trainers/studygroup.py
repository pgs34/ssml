import copy
from typing import Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.utils import unpack_batch


def studygroup(
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    lr: float,
    device: torch.device,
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

        with torch.no_grad():
            err1 = torch.abs(outputs1 - targets)
            err2 = torch.abs(outputs2 - targets)
            gap = err1 > err2
            sign = torch.sign(outputs1 - targets) != torch.sign(outputs2 - targets)
            index1 = torch.where(torch.logical_and(gap, sign))
            index2 = torch.where(torch.logical_and(~gap, sign))
            index3 = torch.where(~sign)

        loss1 = outputs1.sum() * 0.0
        if index1[0].numel() > 0:
            loss1 = loss1 + criterion(
                outputs1[index1],
                outputs2[index1].detach(),
            )
        if index3[0].numel() > 0:
            loss1 = loss1 + criterion(
                outputs1[index3],
                targets[index3],
            )
        loss1.backward()
        optimizer1.step()

        loss2 = outputs2.sum() * 0.0
        if index2[0].numel() > 0:
            loss2 = loss2 + criterion(
                outputs2[index2],
                outputs1[index2].detach(),
            )
        if index3[0].numel() > 0:
            loss2 = loss2 + criterion(
                outputs2[index3],
                targets[index3],
            )
        loss2.backward()
        optimizer2.step()

        train_loss1 += loss1.item()
        train_loss2 += loss2.item()

    return (
        model1,
        model2,
        copy.deepcopy(model1.state_dict()),
        copy.deepcopy(model2.state_dict()),
        train_loss1 / len(train_loader),
        train_loss2 / len(train_loader),
    )
