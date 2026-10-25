import copy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    optimizer: Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)

    return total_loss / len(train_loader.dataset)


def kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    criterion: nn.Module,
    temperature: float = 2.0,
) -> torch.Tensor:
    return criterion(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
    ) * (temperature * temperature)


def studygroup_image(
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    temperature: float = 2.0,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float]:
    model1.train()
    model2.train()
    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")
    train_loss1 = 0.0
    train_loss2 = 0.0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        optimizer1.zero_grad()
        optimizer2.zero_grad()

        logits1 = model1(x)
        logits2 = model2(x)

        pred1 = logits1.argmax(dim=1)
        pred2 = logits2.argmax(dim=1)
        correct1 = pred1 == y
        correct2 = pred2 == y

        index1 = correct1 & ~correct2
        index2 = ~correct1 & correct2
        index3 = ~(index1 | index2)

        loss1 = torch.zeros((), device=device)
        if index2.any():
            loss1 = loss1 + kd_loss(
                logits1[index2],
                logits2[index2].detach(),
                criterion=kl_loss,
                temperature=temperature,
            )
        if index3.any():
            loss1 = loss1 + ce_loss(logits1[index3], y[index3])
        loss1.backward()
        optimizer1.step()

        loss2 = torch.zeros((), device=device)
        if index1.any():
            loss2 = loss2 + kd_loss(
                logits2[index1],
                logits1[index1].detach(),
                criterion=kl_loss,
                temperature=temperature,
            )
        if index3.any():
            loss2 = loss2 + ce_loss(logits2[index3], y[index3])
        loss2.backward()
        optimizer2.step()

        train_loss1 += loss1.item() * x.size(0)
        train_loss2 += loss2.item() * x.size(0)

    return (
        model1,
        model2,
        copy.deepcopy(model1.state_dict()),
        copy.deepcopy(model2.state_dict()),
        train_loss1 / len(train_loader.dataset),
        train_loss2 / len(train_loader.dataset),
    )


def dml_image(
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    alpha: float = 0.5,
    temperature: float = 2.0,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float]:
    model1.train()
    model2.train()
    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")
    train_loss1 = 0.0
    train_loss2 = 0.0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        optimizer1.zero_grad()
        optimizer2.zero_grad()

        logits1 = model1(x)
        logits2 = model2(x)

        loss1_sup = ce_loss(logits1, y)
        loss2_sup = ce_loss(logits2, y)
        loss1_dist = kd_loss(
            logits1,
            logits2.detach(),
            criterion=kl_loss,
            temperature=temperature,
        )
        loss2_dist = kd_loss(
            logits2,
            logits1.detach(),
            criterion=kl_loss,
            temperature=temperature,
        )

        loss1 = loss1_sup + alpha * loss1_dist
        loss2 = loss2_sup + alpha * loss2_dist

        loss1.backward()
        loss2.backward()
        optimizer1.step()
        optimizer2.step()

        train_loss1 += loss1.item() * x.size(0)
        train_loss2 += loss2.item() * x.size(0)

    return (
        model1,
        model2,
        copy.deepcopy(model1.state_dict()),
        copy.deepcopy(model2.state_dict()),
        train_loss1 / len(train_loader.dataset),
        train_loss2 / len(train_loader.dataset),
    )
