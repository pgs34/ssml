from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def evaluate_ts(model: nn.Module, test_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    total_rel_l2 = 0.0
    count = 0

    with torch.no_grad():
        for batch in test_loader:
            inputs = batch["x"].to(device)
            targets = batch["y"].to(device)
            outputs = model(inputs)

            diff = outputs - targets
            batch_size = targets.size(0)
            total_mse += (diff**2).mean().item() * batch_size
            total_mae += diff.abs().mean().item() * batch_size

            diff_norm = torch.norm(diff.view(batch_size, -1), dim=1)
            target_norm = torch.norm(targets.view(batch_size, -1), dim=1)
            total_rel_l2 += (diff_norm / (target_norm + 1e-12)).sum().item()
            count += batch_size

    return {
        "mse": total_mse / count,
        "mae": total_mae / count,
        "rel_l2": total_rel_l2 / count,
    }
