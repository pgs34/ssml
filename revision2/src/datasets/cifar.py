from typing import Literal, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.paths import data_root, downloads_allowed

CIFARDatasetName = Literal["cifar10", "cifar100"]


def subsample_dataset(dataset, num_samples: int, seed: int = 42) -> Subset:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:num_samples]
    return Subset(dataset, indices)


def get_cifar_dataloaders(
    dataset_name: CIFARDatasetName,
    seed: int,
    root_dir: str = None,
    num_samples: int = 5000,
    train_batch_size: int = 128,
    test_batch_size: int = 256,
    subsample_seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    download: bool = None,
) -> Tuple[DataLoader, DataLoader]:
    root_dir = str(data_root(root_dir))
    allow_download = downloads_allowed(root_dir) if download is None else download
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2023, 0.1994, 0.2010),
            ),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2023, 0.1994, 0.2010),
            ),
        ]
    )

    dataset_cls = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    full_train_dataset = dataset_cls(
        root=root_dir,
        train=True,
        download=allow_download,
        transform=transform_train,
    )
    test_dataset = dataset_cls(
        root=root_dir,
        train=False,
        download=allow_download,
        transform=transform_test,
    )
    train_dataset = subsample_dataset(
        full_train_dataset,
        num_samples=num_samples,
        seed=subsample_seed,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    use_persistent_workers = persistent_workers and num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=use_persistent_workers,
    )

    return train_loader, test_loader
