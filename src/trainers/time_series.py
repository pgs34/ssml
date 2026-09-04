import copy
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.ts_evaluation import evaluate_ts
from src.trainers.timedistill import timedistill_regression_pair
from src.trainers.switokd import switokd_regression


def fine_tune_ts(
    model: nn.Module,
    optimizer: Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
) -> Tuple[nn.Module, dict, float]:
    model.train()
    train_loss = 0.0

    for batch in train_loader:
        inputs = batch["x"].to(device)
        targets = batch["y"].to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    return model, copy.deepcopy(model.state_dict()), train_loss / len(train_loader)


def ssml_ts(
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    margin: float = 0.005,
    dist_weight: float = 0.5,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float]:
    model1.train()
    model2.train()
    train_loss1 = 0.0
    train_loss2 = 0.0

    for batch in train_loader:
        inputs = batch["x"].to(device)
        targets = batch["y"].to(device)

        optimizer1.zero_grad()
        optimizer2.zero_grad()
        out1 = model1(inputs)
        out2 = model2(inputs)

        loss_map1 = torch.abs(out1 - targets)
        loss_map2 = torch.abs(out2 - targets)
        err1_t = loss_map1.mean(dim=1)
        err2_t = loss_map2.mean(dim=1)

        imitate1_t = err2_t < (err1_t - margin)
        imitate2_t = err1_t < (err2_t - margin)
        sup_t = ~(imitate1_t | imitate2_t)

        imitate1 = imitate1_t.unsqueeze(1).expand_as(out1)
        imitate2 = imitate2_t.unsqueeze(1).expand_as(out2)
        sup = sup_t.unsqueeze(1).expand_as(out1)

        loss1 = out1.sum() * 0.0
        if imitate1.any():
            loss1 = loss1 + dist_weight * criterion(out1[imitate1], out2[imitate1].detach())
        if sup.any():
            loss1 = loss1 + criterion(out1[sup], targets[sup])
        loss1.backward()
        optimizer1.step()

        loss2 = out2.sum() * 0.0
        if imitate2.any():
            loss2 = loss2 + dist_weight * criterion(out2[imitate2], out1[imitate2].detach())
        if sup.any():
            loss2 = loss2 + criterion(out2[sup], targets[sup])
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


def dml_ts(
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    criterion: nn.Module,
    distillation_loss_fn: nn.Module,
    alpha: float,
    train_loader: DataLoader,
    device: torch.device,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float]:
    model1.train()
    model2.train()
    train_loss1 = 0.0
    train_loss2 = 0.0

    for batch in train_loader:
        inputs = batch["x"].to(device)
        targets = batch["y"].to(device)

        optimizer1.zero_grad()
        optimizer2.zero_grad()
        out1 = model1(inputs)
        out2 = model2(inputs)

        loss1_sup = criterion(out1, targets)
        loss2_sup = criterion(out2, targets)
        loss1_dist = distillation_loss_fn(out1, out2.detach())
        loss2_dist = distillation_loss_fn(out2, out1.detach())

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


def train_single_ts(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Any,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    device: torch.device,
    desc: str,
) -> Dict[str, object]:
    train_curve = []
    val_curve = []
    test_curve = []
    best_val = float("inf")
    best_test = float("inf")
    best_state = None

    for _ in tqdm(range(epochs), desc=desc):
        model, _, train_loss = fine_tune_ts(model, optimizer, criterion, train_loader, device)
        val_m = evaluate_ts(model, val_loader, device)
        test_m = evaluate_ts(model, test_loader, device)
        train_curve.append(train_loss)
        val_curve.append(val_m["mse"])
        test_curve.append(test_m["mse"])

        if val_m["mse"] < best_val:
            best_val = val_m["mse"]
            best_test = test_m["mse"]
            best_state = copy.deepcopy(model.state_dict())
        scheduler.step()

    return {
        "best_mse": best_test,
        "best_val": best_val,
        "train_curve": np.array(train_curve),
        "val_curve": np.array(val_curve),
        "test_curve": np.array(test_curve),
        "best_state": best_state,
    }


def train_pair_ts(
    mode: str,
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    scheduler1: Any,
    scheduler2: Any,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    device: torch.device,
    desc: str,
    warmup_epochs: int = 5,
    margin: float = 0.005,
    dist_weight: float = 0.5,
    teacher_index: int = 1,
) -> Dict[str, object]:
    train_curve1, val_curve1, test_curve1 = [], [], []
    expert_curve = []
    train_curve2, val_curve2, test_curve2 = [], [], []
    best_val1, best_test1, best_state1 = float("inf"), float("inf"), None
    best_val2, best_test2, best_state2 = float("inf"), float("inf"), None
    distillation_loss_fn = nn.MSELoss()

    for epoch in tqdm(range(epochs), desc=desc):
        if epoch < warmup_epochs:
            model1, _, train_loss1 = fine_tune_ts(model1, optimizer1, criterion, train_loader, device)
            model2, _, train_loss2 = fine_tune_ts(model2, optimizer2, criterion, train_loader, device)
        elif mode == "ssml":
            model1, model2, _, _, train_loss1, train_loss2 = ssml_ts(
                model1,
                model2,
                optimizer1,
                optimizer2,
                criterion,
                train_loader,
                device,
                margin=margin,
                dist_weight=dist_weight,
            )
        elif mode == "switokd":
            # PatchTST is the stronger solo forecaster on both ETTh1 and Weather,
            # so by default model1 plays SwitOKD's teacher.
            if teacher_index == 1:
                teacher, student = model1, model2
                opt_t, opt_s = optimizer1, optimizer2
            else:
                teacher, student = model2, model1
                opt_t, opt_s = optimizer2, optimizer1
            student, teacher, _, _, loss_s, loss_t, stats = switokd_regression(
                student,
                teacher,
                opt_s,
                opt_t,
                criterion,
                train_loader,
                device,
            )
            if teacher_index == 1:
                train_loss1, train_loss2 = loss_t, loss_s
            else:
                train_loss1, train_loss2 = loss_s, loss_t
            expert_curve.append(stats["expert_mode_ratio"])
        elif mode == "dml":
            model1, model2, _, _, train_loss1, train_loss2 = dml_ts(
                model1,
                model2,
                optimizer1,
                optimizer2,
                criterion,
                distillation_loss_fn,
                0.5,
                train_loader,
                device,
            )
        else:
            raise ValueError(f"Unknown pair training mode: {mode}")

        val1 = evaluate_ts(model1, val_loader, device)
        val2 = evaluate_ts(model2, val_loader, device)
        test1 = evaluate_ts(model1, test_loader, device)
        test2 = evaluate_ts(model2, test_loader, device)

        train_curve1.append(train_loss1)
        val_curve1.append(val1["mse"])
        test_curve1.append(test1["mse"])
        train_curve2.append(train_loss2)
        val_curve2.append(val2["mse"])
        test_curve2.append(test2["mse"])

        if val1["mse"] < best_val1:
            best_val1 = val1["mse"]
            best_test1 = test1["mse"]
            best_state1 = copy.deepcopy(model1.state_dict())
        if val2["mse"] < best_val2:
            best_val2 = val2["mse"]
            best_test2 = test2["mse"]
            best_state2 = copy.deepcopy(model2.state_dict())

        scheduler1.step()
        scheduler2.step()

    result: Dict[str, object] = {
        "best_mse1": best_test1,
        "best_val1": best_val1,
        "train_curve1": np.array(train_curve1),
        "val_curve1": np.array(val_curve1),
        "test_curve1": np.array(test_curve1),
        "best_state1": best_state1,
        "best_mse2": best_test2,
        "best_val2": best_val2,
        "train_curve2": np.array(train_curve2),
        "val_curve2": np.array(val_curve2),
        "test_curve2": np.array(test_curve2),
        "best_state2": best_state2,
    }
    if mode == "switokd":
        result["expert_mode_curve"] = np.array(expert_curve)
    return result


def train_timedistill_pair_ts(
    model1: nn.Module,
    model2: nn.Module,
    teacher1: nn.Module,
    teacher2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    scheduler1: Any,
    scheduler2: Any,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    device: torch.device,
    desc: str,
    warmup_epochs: int = 5,
) -> Dict[str, object]:
    train_curve1, val_curve1, test_curve1 = [], [], []
    train_curve2, val_curve2, test_curve2 = [], [], []
    best_val1, best_test1, best_state1 = float("inf"), float("inf"), None
    best_val2, best_test2, best_state2 = float("inf"), float("inf"), None

    for parameter in teacher1.parameters():
        parameter.requires_grad_(False)
    for parameter in teacher2.parameters():
        parameter.requires_grad_(False)

    for epoch in tqdm(range(epochs), desc=desc):
        if epoch < warmup_epochs:
            model1, _, train_loss1 = fine_tune_ts(model1, optimizer1, criterion, train_loader, device)
            model2, _, train_loss2 = fine_tune_ts(model2, optimizer2, criterion, train_loader, device)
        else:
            model1, model2, _, _, train_loss1, train_loss2 = timedistill_regression_pair(
                model1,
                model2,
                teacher1,
                teacher2,
                optimizer1,
                optimizer2,
                criterion,
                train_loader,
                device,
                alpha=0.5,
                scale_weight=0.5,
                frequency_weight=0.05,
                frequency_temperature=0.5,
            )

        val1 = evaluate_ts(model1, val_loader, device)
        val2 = evaluate_ts(model2, val_loader, device)
        test1 = evaluate_ts(model1, test_loader, device)
        test2 = evaluate_ts(model2, test_loader, device)

        train_curve1.append(train_loss1)
        val_curve1.append(val1["mse"])
        test_curve1.append(test1["mse"])
        train_curve2.append(train_loss2)
        val_curve2.append(val2["mse"])
        test_curve2.append(test2["mse"])

        if val1["mse"] < best_val1:
            best_val1 = val1["mse"]
            best_test1 = test1["mse"]
            best_state1 = copy.deepcopy(model1.state_dict())
        if val2["mse"] < best_val2:
            best_val2 = val2["mse"]
            best_test2 = test2["mse"]
            best_state2 = copy.deepcopy(model2.state_dict())

        scheduler1.step()
        scheduler2.step()

    return {
        "best_mse1": best_test1,
        "best_val1": best_val1,
        "train_curve1": np.array(train_curve1),
        "val_curve1": np.array(val_curve1),
        "test_curve1": np.array(test_curve1),
        "best_state1": best_state1,
        "best_mse2": best_test2,
        "best_val2": best_val2,
        "train_curve2": np.array(train_curve2),
        "val_curve2": np.array(val_curve2),
        "test_curve2": np.array(test_curve2),
        "best_state2": best_state2,
    }
