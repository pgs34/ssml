import csv
import os
import random
from os import PathLike
from typing import Any, Mapping, Sequence, Tuple, Union

import numpy as np
import torch

PathLikeStr = Union[str, PathLike[str]]


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _to_csv_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_results(
    path: PathLikeStr,
    results: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> None:
    os.makedirs(os.path.dirname(os.fspath(path)), exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:
            row = {key: _to_csv_value(result[key]) for key in fieldnames}
            writer.writerow(row)

Batch = Union[Mapping[str, torch.Tensor], Sequence[torch.Tensor]]


def unpack_batch(batch: Batch, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, Mapping):
        return batch["x"].to(device), batch["y"].to(device)
    return batch[0].to(device), batch[1].to(device)