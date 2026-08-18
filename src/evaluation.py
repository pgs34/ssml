import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils import unpack_batch


def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_rel_l2 = 0.0
    count = 0

    with torch.no_grad():
        for batch in test_loader:
            inputs, targets = unpack_batch(batch, device)
            outputs = model(inputs)

            diff = outputs - targets
            diff_norm = torch.norm(diff.view(diff.size(0), -1), dim=1)
            target_norm = torch.norm(targets.view(targets.size(0), -1), dim=1)
            rel_l2 = diff_norm / (target_norm + 1e-12)

            total_rel_l2 += rel_l2.sum().item()
            count += rel_l2.size(0)

    return total_rel_l2 / count