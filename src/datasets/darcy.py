from typing import Tuple

import torch
from neuralop.data.datasets import DarcyDataset
from torch.utils.data import DataLoader, Subset

from src.paths import data_root


def split_dataset(
    dataset,
    split_ratio: float = 0.8,
    seed: int = 0,
) -> Tuple[Subset, Subset]:
    n_samples = len(dataset)
    indices = torch.randperm(n_samples, generator=torch.Generator().manual_seed(seed))
    n_train = int(split_ratio * n_samples)

    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    return Subset(dataset, train_idx), Subset(dataset, test_idx)


def subsample_dataset(dataset, n_samples: int, seed: int = 0) -> Subset:
    dataset_size = len(dataset)
    if n_samples > dataset_size:
        raise ValueError("n_samples must be less than or equal to dataset size.")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_size, generator=generator)[:n_samples]

    return Subset(dataset, indices)


def get_dataset_loader(
    dataset_name: str,
    batch_size: int,
    seed: int = 0,
    root_dir: str = None,
) -> Tuple[DataLoader, DataLoader, int, int]:
    if dataset_name != "DarcyFlow":
        raise ValueError(f"Dataset {dataset_name} not supported yet.")

    root_dir = str(data_root() / "darcy") if root_dir is None else str(data_root(root_dir))
    dataset = DarcyDataset(
        root_dir=root_dir,
        n_train=1000,
        n_tests=[100],
        batch_size=batch_size,
        test_batch_sizes=[batch_size],
        train_resolution=64,
        test_resolutions=[64],
        download=False,
    )

    train_set, shifted_test_set = split_dataset(
        dataset.train_db,
        split_ratio=0.8,
        seed=seed,
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(shifted_test_set, batch_size=batch_size, shuffle=False)

    sample_batch = next(iter(train_loader))
    in_channels = sample_batch["x"].shape[1]
    out_channels = sample_batch["y"].shape[1]

    return train_loader, test_loader, in_channels, out_channels
