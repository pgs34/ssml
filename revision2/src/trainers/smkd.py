"""SMKD: Selective Mutual Knowledge Distillation (Li et al., IJCNN 2023).

Reimplementation used as a *confidence-gated* baseline against SSML's
*error-gated* rule.  Equation numbers refer to the published paper
(doi:10.1109/IJCNN54540.2023.10191991).

SMKD admits a peer's knowledge on a given sample only when that peer is certain
enough, where certainty is measured by the entropy of its predictive
distribution:

    L_{B->A} = H(q~_B, p_A)  if H(p_B) <  chi                            (Eq. 4)
             = 0             if H(p_B) >= chi

    L_{A->B} = H(q~_A, p_B)  if H(p_A) <  chi                            (Eq. 5)
             = 0             if H(p_A) >= chi

    L_A = H(q~_A, p_A) + L_{B->A},   L_B = H(q~_B, p_B) + L_{A->B}

The transferred target is the refined label rather than the raw prediction,

    q~ = (1 - eps) q + eps p                                             (Eq. 3)

with q the one-hot label; eps = 0 recovers plain cross-entropy and eps > 0 is
the label-smoothing variant (the "LS" column of the paper's Table I).

The selection threshold follows the generic schedule

    chi = ( H(u) / eta ) * 2 h( t/Gamma - 0.5, b2 ),  h(x, b) = 1/(1+e^{-bx})  (Eq. 6)

where u is the uniform distribution, so H(u) = log C, t is the current epoch and
Gamma the total number of epochs.

    b2 =  0  -> SMKD-S, a constant threshold chi = H(u)/eta
    b2 >  0  -> chi grows with t   (selection relaxed late in training)
    b2 <  0  -> chi shrinks with t (selection progressively tightened)

The paper adopts b2 < 0 by default for SMKD-P and plots b2 = -8; that is the
default here, and it is the variant the manuscript refers to as "progressively
tightened".
"""

import copy
import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def smkd_threshold(
    epoch: int,
    total_epochs: int,
    num_classes: int,
    eta: float = 2.0,
    b2: float = -8.0,
) -> float:
    """Entropy selection threshold chi at ``epoch`` (Eq. 6).

    ``b2 = 0`` gives the static SMKD-S threshold H(u)/eta; ``b2 < 0`` gives the
    progressively tightened SMKD-P schedule.
    """
    entropy_uniform = math.log(num_classes)
    progress = (epoch / max(total_epochs, 1)) - 0.5
    logistic = 1.0 / (1.0 + math.exp(-b2 * progress))
    return (entropy_uniform / eta) * 2.0 * logistic


def _entropy(probs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return -(probs * torch.log(probs + eps)).sum(dim=1)


def _refined_label(
    one_hot: torch.Tensor, probs: torch.Tensor, label_eps: float
) -> torch.Tensor:
    """q~ = (1 - eps) q + eps p  (Eq. 3), treated as a target."""
    return ((1.0 - label_eps) * one_hot + label_eps * probs).detach()


def _soft_cross_entropy(target: torch.Tensor, log_probs: torch.Tensor) -> torch.Tensor:
    """H(target, p) per sample, with ``log_probs`` = log p."""
    return -(target * log_probs).sum(dim=1)


def smkd_image(
    model1: nn.Module,
    model2: nn.Module,
    optimizer1: Optimizer,
    optimizer2: Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    num_classes: int,
    eta: float = 2.0,
    b2: float = -8.0,
    label_eps: float = 0.1,
) -> Tuple[nn.Module, nn.Module, dict, dict, float, float, Dict[str, float]]:
    """One epoch of SMKD-P on a classification pair.

    Set ``b2 = 0`` to obtain the static SMKD-S variant.  Returns the usual
    six-tuple plus the realised selection ratios, which are the confidence-gate
    analogue of SSML's routing statistics.
    """
    model1.train()
    model2.train()

    chi = smkd_threshold(epoch, total_epochs, num_classes, eta=eta, b2=b2)

    train_loss1 = 0.0
    train_loss2 = 0.0
    selected1 = 0  # samples on which model1 was confident enough to teach model2
    selected2 = 0
    n_seen = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)
        one_hot = F.one_hot(y, num_classes=num_classes).float()

        logits1 = model1(x)
        logits2 = model2(x)
        log_probs1 = F.log_softmax(logits1, dim=1)
        log_probs2 = F.log_softmax(logits2, dim=1)
        probs1 = log_probs1.exp()
        probs2 = log_probs2.exp()

        with torch.no_grad():
            confident1 = _entropy(probs1) < chi
            confident2 = _entropy(probs2) < chi

        refined1 = _refined_label(one_hot, probs1, label_eps)
        refined2 = _refined_label(one_hot, probs2, label_eps)

        # model1: self term + knowledge admitted from model2 where model2 is confident
        optimizer1.zero_grad()
        loss1 = _soft_cross_entropy(refined1, log_probs1).mean()
        # normalised by the number of admitted samples for this direction; the
        # paper's pseudocode prints the opposite index, which is a typo
        if confident2.any():
            loss1 = loss1 + _soft_cross_entropy(
                refined2[confident2], log_probs1[confident2]
            ).sum() / confident2.sum()
        loss1.backward()  # graphs of the two peers are disjoint: peer targets are detached

        # model2: self term + knowledge admitted from model1 where model1 is confident
        optimizer2.zero_grad()
        loss2 = _soft_cross_entropy(refined2, log_probs2).mean()
        if confident1.any():
            loss2 = loss2 + _soft_cross_entropy(
                refined1[confident1], log_probs2[confident1]
            ).sum() / confident1.sum()
        loss2.backward()

        optimizer1.step()
        optimizer2.step()

        selected1 += int(confident1.sum())
        selected2 += int(confident2.sum())
        n_seen += x.size(0)
        train_loss1 += loss1.item() * x.size(0)
        train_loss2 += loss2.item() * x.size(0)

    stats = {
        "chi": chi,
        "selected_ratio1": selected1 / max(n_seen, 1),
        "selected_ratio2": selected2 / max(n_seen, 1),
    }

    return (
        model1,
        model2,
        copy.deepcopy(model1.state_dict()),
        copy.deepcopy(model2.state_dict()),
        train_loss1 / max(n_seen, 1),
        train_loss2 / max(n_seen, 1),
        stats,
    )
