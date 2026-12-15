import os
import shutil
import urllib.error
import urllib.request
from typing import Tuple

import scipy.io as sio
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.paths import data_root, require_local_download


BURGERS_DATA_URLS = (
    "https://ssd.mathworks.com/supportfiles/nnet/data/burgers1d/burgers_data_R10.mat",
)


def get_dataset_loader(
    dataset_name: str,
    batch_size: int,
    seed: int = 0,
    root_dir: str = None,
) -> Tuple[DataLoader, DataLoader, int, int]:
    if dataset_name != "Burgers":
        raise ValueError(f"Dataset {dataset_name} not supported yet.")

    root_dir = str(data_root(root_dir))
    data_file = os.path.join(root_dir, "burgers_data_R10.mat")
    if not os.path.exists(data_file):
        require_local_download(root_dir, "Burgers")
        os.makedirs(root_dir, exist_ok=True)
        _download_burgers_data(data_file)

    data = sio.loadmat(data_file)
    x_data = torch.tensor(data["a"], dtype=torch.float32)[:, ::8].unsqueeze(1)
    y_data = torch.tensor(data["u"], dtype=torch.float32)[:, ::8].unsqueeze(1)

    n_train = 1000
    n_test = 100

    train_dataset = TensorDataset(x_data[:n_train], y_data[:n_train])
    test_dataset = TensorDataset(
        x_data[n_train : n_train + n_test],
        y_data[n_train : n_train + n_test],
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    sample_batch = next(iter(train_loader))
    in_channels = sample_batch[0].shape[1]
    out_channels = sample_batch[1].shape[1]

    return train_loader, test_loader, in_channels, out_channels


def _download_burgers_data(data_file: str) -> None:
    errors = []
    for url in BURGERS_DATA_URLS:
        try:
            print(f"Downloading Burgers data to {data_file}")
            with urllib.request.urlopen(url, timeout=120) as response:
                with open(data_file, "wb") as f:
                    shutil.copyfileobj(response, f)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url}: {exc}")
            if os.path.exists(data_file):
                os.remove(data_file)

    raise RuntimeError(
        f"Failed to download Burgers data to {data_file}.\n"
        "You can also place burgers_data_R10.mat manually under ./data/.\n"
        + "\n".join(errors)
    )
