import copy
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.utils import unpack_batch


def _pool_like_ordered_output(x: torch.Tensor, level: int) -> torch.Tensor:
    if level == 1:
        return x
    if x.dim() == 2:
        size = max(1, x.size(-1) // level)
        return F.adaptive_avg_pool1d(x.unsqueeze(1), size).squeeze(1)
    if x.dim() == 3:
        size = max(1, x.size(-1) // level)
        return F.adaptive_avg_pool1d(x, size)
    if x.dim() == 4:
        height = max(1, x.size(-2) // level)
        width = max(1, x.size(-1) // level)
        return F.adaptive_avg_pool2d(x, (height, width))
    raise ValueError(f"Unsupported output rank for TimeDistill-style pooling: {x.dim()}")


def multi_scale_output_loss(
    student_output: torch.Tensor,
    teacher_output: torch.Tensor,
    levels: Iterable[int] = (1, 2, 4),
) -> torch.Tensor:
    losses = []
    for level in levels:
        student_pooled = _pool_like_ordered_output(student_output, level)
        teacher_pooled = _pool_like_ordered_output(teacher_output, level)
        losses.append(F.mse_loss(student_pooled, teacher_pooled))
    return torch.stack(losses).mean()


def frequency_output_loss(
    student_output: torch.Tensor,
    teacher_output: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    if student_output.dim() in (2, 3):
        student_amp = torch.fft.rfft(student_output, dim=-1).abs()
        teacher_amp = torch.fft.rfft(teacher_output, dim=-1).abs()
    elif student_output.dim() == 4:
        student_amp = torch.fft.rfft2(student_output, dim=(-2, -1)).abs()
        teacher_amp = torch.fft.rfft2(teacher_output, dim=(-2, -1)).abs()
    else:
        raise ValueError(f"Unsupported output rank for TimeDistill-style FFT: {student_output.dim()}")

    student_amp = torch.log1p(student_amp).flatten(start_dim=1)
    teacher_amp = torch.log1p(teacher_amp).flatten(start_dim=1)

    return F.kl_div(
        F.log_softmax(student_amp / temperature, dim=-1),
        F.softmax(teacher_amp / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature * temperature)


def timedistill_output_loss(
    student_output: torch.Tensor,
    teacher_output: torch.Tensor,
    scale_weight: float = 0.5,
    frequency_weight: float = 0.05,
    levels: Iterable[int] = (1, 2, 4),
    frequency_temperature: float = 0.5,
) -> torch.Tensor:
    teacher_output = teacher_output.detach()
    return (
        scale_weight * multi_scale_output_loss(student_output, teacher_output, levels)
        + frequency_weight * frequency_output_loss(
            student_output,
            teacher_output,
            temperature=frequency_temperature,
        )
    )


def classification_logit_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits.detach() / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature * temperature)


def timedistill_image_pair(
    model1: nn.Module,
    model2: nn.Module,
    teacher1: nn.Module,
    teacher2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    alpha: float = 0.5,
    logit_weight: float = 0.5,
    scale_weight: float = 0.5,
    frequency_weight: float = 0.05,
    kd_temperature: float = 2.0,
    frequency_temperature: float = 0.5,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float]:
    model1.train()
    model2.train()
    teacher1.eval()
    teacher2.eval()
    ce_loss = nn.CrossEntropyLoss()
    train_loss1 = 0.0
    train_loss2 = 0.0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        with torch.no_grad():
            teacher_logits1 = teacher1(x)
            teacher_logits2 = teacher2(x)

        optimizer1.zero_grad()
        logits1 = model1(x)
        loss1_sup = ce_loss(logits1, y)
        loss1_kd = classification_logit_kd_loss(
            logits1,
            teacher_logits2,
            temperature=kd_temperature,
        )
        loss1_td = timedistill_output_loss(
            logits1,
            teacher_logits2,
            scale_weight=scale_weight,
            frequency_weight=frequency_weight,
            frequency_temperature=frequency_temperature,
        )
        loss1 = loss1_sup + alpha * (logit_weight * loss1_kd + loss1_td)
        loss1.backward()
        optimizer1.step()

        optimizer2.zero_grad()
        logits2 = model2(x)
        loss2_sup = ce_loss(logits2, y)
        loss2_kd = classification_logit_kd_loss(
            logits2,
            teacher_logits1,
            temperature=kd_temperature,
        )
        loss2_td = timedistill_output_loss(
            logits2,
            teacher_logits1,
            scale_weight=scale_weight,
            frequency_weight=frequency_weight,
            frequency_temperature=frequency_temperature,
        )
        loss2 = loss2_sup + alpha * (logit_weight * loss2_kd + loss2_td)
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


def timedistill_regression_pair(
    model1: nn.Module,
    model2: nn.Module,
    teacher1: nn.Module,
    teacher2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    alpha: float = 0.5,
    scale_weight: float = 0.5,
    frequency_weight: float = 0.05,
    frequency_temperature: float = 0.5,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float]:
    model1.train()
    model2.train()
    teacher1.eval()
    teacher2.eval()
    train_loss1 = 0.0
    train_loss2 = 0.0

    for batch in train_loader:
        inputs, targets = unpack_batch(batch, device)

        with torch.no_grad():
            teacher_outputs1 = teacher1(inputs)
            teacher_outputs2 = teacher2(inputs)

        optimizer1.zero_grad()
        outputs1 = model1(inputs)
        loss1_sup = criterion(outputs1, targets)
        loss1_td = timedistill_output_loss(
            outputs1,
            teacher_outputs2,
            scale_weight=scale_weight,
            frequency_weight=frequency_weight,
            frequency_temperature=frequency_temperature,
        )
        loss1 = loss1_sup + alpha * loss1_td
        loss1.backward()
        optimizer1.step()

        optimizer2.zero_grad()
        outputs2 = model2(inputs)
        loss2_sup = criterion(outputs2, targets)
        loss2_td = timedistill_output_loss(
            outputs2,
            teacher_outputs1,
            scale_weight=scale_weight,
            frequency_weight=frequency_weight,
            frequency_temperature=frequency_temperature,
        )
        loss2 = loss2_sup + alpha * loss2_td
        loss2.backward()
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
