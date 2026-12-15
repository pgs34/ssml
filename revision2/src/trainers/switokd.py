"""SwitOKD: Switchable Online Knowledge Distillation (Qian et al., ECCV 2022).

Reimplementation used as a *model-level* gating baseline against SSML's
*unit-level* gate.  Equation numbers refer to the published paper
(doi:10.1007/978-3-031-20083-0_27, arXiv:2209.04996).

The method maintains an asymmetric teacher/student pair and switches the whole
pair between two modes once per optimisation step:

  distillation gap      G = || p_s^tau - p_t^tau ||_1                    (Sec 2.5)
  switching threshold   delta = || p_s^tau - y ||_1
                                - exp( - ||p_t^tau - y||_1
                                       / ( ||p_s^tau - y||_1
                                           + ||p_t^tau - y||_1 ) )
                                  * || p_t^tau - y ||_1                  (Eq. 13)

  learning mode (G <= delta)   both networks are updated                 (Eq. 5, 6)
      L_s = CE(y, p_s) + alpha * tau^2 * KL(p_t^tau || p_s^tau)
      L_t = CE(y, p_t) + beta  * tau^2 * KL(p_s^tau || p_t^tau)

  expert mode   (G >  delta AND ||p_t-y||_1 < ||p_s-y||_1)
                               the teacher is frozen, only the student moves (Eq. 8)
      L_s = CE(y, p_s) + alpha * tau^2 * KL(p_t^tau || p_s^tau)

The second clause of the expert-mode condition is taken from the authors'
released code rather than from Algorithm 1; see ``switokd_expert_mode``.

Following the paper's CIFAR-10/100 setting we default to alpha = beta = tau = 1.

The regression variant keeps the identical switching rule and replaces the
softmax outputs by the raw predictions and the KL term by the task loss, which
is well defined because Eqs. (10)-(11) only rely on the triangle inequality
|| p_s - p_t ||_1 >= | ||p_s - y||_1 - ||p_t - y||_1 |, valid for any norm.
"""

import copy
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from src.utils import unpack_batch


# The paper uses alpha = beta = tau = 1 for CIFAR.  The revision tables report
# SwitOKD at alpha = beta = 0.5 to match the always-on DML coefficient and the
# forecasting SSML coefficient; SSML's selected-loss coefficient is task dependent.
# The value used is recorded in each run's log.
DEFAULT_ALPHA = float(os.environ.get("SWITOKD_ALPHA", "1.0"))
DEFAULT_BETA = float(os.environ.get("SWITOKD_BETA", os.environ.get("SWITOKD_ALPHA", "1.0")))


def _l1_rowwise(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample l1 distance, flattening every non-batch dimension."""
    return (a - b).flatten(start_dim=1).abs().sum(dim=1)


def switokd_gap_and_threshold(
    pred_student: torch.Tensor,
    pred_teacher: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Distillation gap G, threshold delta, and the two supervised distances.

    Every quantity is a per-sample l1 distance reduced by a batch mean, which is
    what the authors' reference implementation does (``dist_s_label`` and
    ``dist_s_t`` in hfutqian/SwitOKD): the switch is evaluated once per
    optimisation step rather than per sample.
    """
    student_err = _l1_rowwise(pred_student, target).mean()
    teacher_err = _l1_rowwise(pred_teacher, target).mean()
    gap = _l1_rowwise(pred_student, pred_teacher).mean()

    ratio = teacher_err / (student_err + teacher_err + eps)
    threshold = student_err - torch.exp(-ratio) * teacher_err

    return gap, threshold, student_err, teacher_err


def switokd_expert_mode(
    pred_student: torch.Tensor,
    pred_teacher: torch.Tensor,
    target: torch.Tensor,
) -> bool:
    """Whether this step runs in expert mode (teacher frozen).

    The reference implementation gates on ``ps_pt > delta and t_label < s_label``
    in all four released variants (CIFAR-10, CIFAR-100, Tiny-ImageNet, ImageNet).
    The second clause does not appear in Algorithm 1 of the paper but is
    essential: pausing the teacher is only meaningful while the teacher is in
    fact the better of the two, otherwise a student that has overtaken its
    teacher would freeze it permanently.
    """
    gap, threshold, student_err, teacher_err = switokd_gap_and_threshold(
        pred_student, pred_teacher, target
    )
    return bool(gap > threshold) and bool(teacher_err < student_err)


def switokd_image(
    student: nn.Module,
    teacher: nn.Module,
    optimizer_student: Optimizer,
    optimizer_teacher: Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    temperature: float = 1.0,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float, Dict[str, float]]:
    """One epoch of SwitOKD on a classification pair.

    Returns the usual six-tuple plus a dict of switching statistics, so the
    fraction of steps spent in expert mode can be reported.
    """
    student.train()
    teacher.train()
    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")

    train_loss_student = 0.0
    train_loss_teacher = 0.0
    n_expert = 0
    n_steps = 0
    n_seen = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        logits_student = student(x)
        logits_teacher = teacher(x)

        # --- switching decision (Algorithm 1, lines 3-5) -------------------
        with torch.no_grad():
            probs_student = F.softmax(logits_student / temperature, dim=1)
            probs_teacher = F.softmax(logits_teacher / temperature, dim=1)
            one_hot = F.one_hot(y, num_classes=logits_student.size(1)).float()
            expert_mode = switokd_expert_mode(probs_student, probs_teacher, one_hot)

        # --- student always learns from the teacher (Eq. 5 / Eq. 8) -------
        optimizer_student.zero_grad()
        loss_student = ce_loss(logits_student, y) + alpha * (temperature ** 2) * kl_loss(
            F.log_softmax(logits_student / temperature, dim=1),
            F.softmax(logits_teacher.detach() / temperature, dim=1),
        )
        loss_student.backward()
        optimizer_student.step()

        # --- teacher moves only in learning mode (Eq. 6) ------------------
        if expert_mode:
            loss_teacher = torch.zeros((), device=device)
        else:
            # reuse the forward pass the gate was evaluated on, so the switching
            # decision and the teacher loss refer to the same stochastic pass
            optimizer_teacher.zero_grad()
            loss_teacher = ce_loss(logits_teacher, y) + beta * (temperature ** 2) * kl_loss(
                F.log_softmax(logits_teacher / temperature, dim=1),
                F.softmax(logits_student.detach() / temperature, dim=1),
            )
            loss_teacher.backward()
            optimizer_teacher.step()

        n_expert += int(expert_mode)
        n_steps += 1
        n_seen += x.size(0)
        train_loss_student += loss_student.item() * x.size(0)
        train_loss_teacher += float(loss_teacher.detach()) * x.size(0)

    stats = {
        "expert_mode_ratio": n_expert / max(n_steps, 1),
        "learning_mode_ratio": 1.0 - n_expert / max(n_steps, 1),
    }

    return (
        student,
        teacher,
        copy.deepcopy(student.state_dict()),
        copy.deepcopy(teacher.state_dict()),
        train_loss_student / max(n_seen, 1),
        train_loss_teacher / max(n_seen, 1),
        stats,
    )


def switokd_regression(
    student: nn.Module,
    teacher: nn.Module,
    optimizer_student: Optimizer,
    optimizer_teacher: Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
    lr: Optional[float] = None,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float, Dict[str, float]]:
    """One epoch of SwitOKD on a regression pair (operator learning / forecasting).

    The switching rule is unchanged; the softmax outputs are replaced by the raw
    predictions and the KL imitation term by ``criterion`` (MSE), which keeps the
    gap and the threshold on the same scale as the supervised error.
    """
    student.train()
    teacher.train()

    train_loss_student = 0.0
    train_loss_teacher = 0.0
    n_expert = 0
    n_steps = 0

    for batch in train_loader:
        inputs, targets = unpack_batch(batch, device)

        out_student = student(inputs)
        out_teacher = teacher(inputs)

        with torch.no_grad():
            expert_mode = switokd_expert_mode(out_student, out_teacher, targets)

        optimizer_student.zero_grad()
        loss_student = criterion(out_student, targets) + alpha * criterion(
            out_student, out_teacher.detach()
        )
        loss_student.backward()
        optimizer_student.step()

        if expert_mode:
            loss_teacher = torch.zeros((), device=device)
        else:
            # reuse the forward pass the gate was evaluated on
            optimizer_teacher.zero_grad()
            loss_teacher = criterion(out_teacher, targets) + beta * criterion(
                out_teacher, out_student.detach()
            )
            loss_teacher.backward()
            optimizer_teacher.step()

        n_expert += int(expert_mode)
        n_steps += 1
        train_loss_student += loss_student.item()
        train_loss_teacher += float(loss_teacher.detach())

    stats = {
        "expert_mode_ratio": n_expert / max(n_steps, 1),
        "learning_mode_ratio": 1.0 - n_expert / max(n_steps, 1),
    }

    return (
        student,
        teacher,
        copy.deepcopy(student.state_dict()),
        copy.deepcopy(teacher.state_dict()),
        train_loss_student / max(n_steps, 1),
        train_loss_teacher / max(n_steps, 1),
        stats,
    )
