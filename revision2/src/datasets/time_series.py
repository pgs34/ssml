import os
import shutil
import urllib.error
import urllib.request
import zipfile
from importlib import import_module
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.paths import data_root as resolve_data_root, require_local_download

TSDatasetName = Literal["ETTh1", "ETTh2", "ETTm1", "Weather", "Electricity", "Traffic"]

DOWNLOAD_URLS: Dict[TSDatasetName, Tuple[str, ...]] = {
    "ETTh1": ("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",),
    "ETTh2": ("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",),
    "ETTm1": ("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",),
    "Weather": (),
    "Electricity": (),
    "Traffic": (),
}
TIME_SERIES_LIBRARY_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot"


class TSDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        flag: Literal["train", "val", "test"] = "train",
        seq_len: int = 336,
        pred_len: int = 96,
        scale: bool = True,
        n_vars_limit: Optional[int] = None,
        protocol: str = "controlled",
    ) -> None:
        if flag not in ["train", "val", "test"]:
            raise ValueError("flag must be one of train, val, or test.")

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.scale = scale

        df = pd.read_csv(data_path)
        if "date" in df.columns:
            df = df.drop(columns=["date"])

        data = df.values.astype(np.float64 if protocol == "standard" else np.float32)
        if n_vars_limit is not None:
            data = data[:, :n_vars_limit]

        total_len = len(data)
        borders = {
            "train": (0, int(total_len * 0.6)),
            "val": (int(total_len * 0.6), int(total_len * 0.8)),
            "test": (int(total_len * 0.8), total_len),
        }
        if protocol == "standard":
            train_end = 12 * 30 * 24 if "ETTh" in os.path.basename(data_path) else int(total_len * 0.7)
            val_end = train_end + 4 * 30 * 24 if "ETTh" in os.path.basename(data_path) else total_len - int(total_len * 0.2)
            test_end = train_end + 8 * 30 * 24 if "ETTh" in os.path.basename(data_path) else total_len
            if total_len < test_end:
                raise ValueError("Dataset is shorter than the standard split")
            borders = {"train": (0, train_end), "val": (train_end - seq_len, val_end),
                       "test": (val_end - seq_len, test_end)}
        elif protocol != "controlled":
            raise ValueError(f"Unknown forecasting data protocol: {protocol}")
        start, end = borders[flag]
        self.protocol = protocol
        self.train_end = borders["train"][1]
        self.interval = (start, end)

        if scale:
            scaler = StandardScaler()
            scaler.fit(data[: self.train_end])
            self.scaler_mean = scaler.mean_.copy()
            self.scaler_scale = scaler.scale_.copy()
            data = scaler.transform(data)

        self.data = data[start:end].astype(np.float32, copy=False)

    def __len__(self) -> int:
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return {
            "x": torch.tensor(x).T,
            "y": torch.tensor(y).T,
        }


def get_ts_loader(
    dataset_name: TSDatasetName,
    batch_size: int = 32,
    seq_len: int = 336,
    pred_len: int = 96,
    data_root: Optional[str] = None,
    auto_download: bool = True,
    n_vars_limit: Optional[int] = None,
    protocol: str = "controlled",
    seed: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    data_root = str(resolve_data_root(data_root))

    paths = {
        "ETTh1": os.path.join(data_root, "ETT-small", "ETTh1.csv"),
        "ETTh2": os.path.join(data_root, "ETT-small", "ETTh2.csv"),
        "ETTm1": os.path.join(data_root, "ETT-small", "ETTm1.csv"),
        "Weather": os.path.join(data_root, "weather", "weather.csv"),
        "Electricity": os.path.join(data_root, "electricity", "electricity.csv"),
        "Traffic": os.path.join(data_root, "traffic", "traffic.csv"),
    }
    if dataset_name not in paths:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    data_path = paths[dataset_name]
    if not os.path.exists(data_path):
        if auto_download:
            require_local_download(data_root, dataset_name)
            _download_dataset(dataset_name, data_root, data_path)
        else:
            raise FileNotFoundError(
                f"Time-series data file not found: {data_path}\n"
                "Set TS_DATA_ROOT or pass data_root to point at the directory that contains "
                "ETT-small/, weather/, electricity/, and traffic/."
            )

    loaders = {}
    for flag in ["train", "val", "test"]:
        dataset = TSDataset(
            data_path,
            flag=flag,
            seq_len=seq_len,
            pred_len=pred_len,
            n_vars_limit=n_vars_limit,
            protocol=protocol,
        )
        loaders[flag] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(flag == "train"),
            num_workers=2,
            pin_memory=True,
            drop_last=(flag == "train"),
            generator=torch.Generator().manual_seed(seed + (0 if flag == "train" else 10000 if flag == "val" else 20000)),
        )

    sample = next(iter(loaders["train"]))
    n_vars = sample["x"].shape[1]

    print(
        f"[{dataset_name}] n_vars={n_vars}, "
        f"train={len(loaders['train'].dataset)}, "
        f"val={len(loaders['val'].dataset)}, "
        f"test={len(loaders['test'].dataset)}"
    )

    return loaders["train"], loaders["val"], loaders["test"], n_vars


def _download_dataset(dataset_name: TSDatasetName, data_root: str, data_path: str) -> None:
    urls = DOWNLOAD_URLS.get(dataset_name, ())
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    errors = []
    for url in urls:
        try:
            print(f"Downloading {dataset_name} dataset to {data_path}")
            with urllib.request.urlopen(url, timeout=60) as response:
                with open(data_path, "wb") as f:
                    shutil.copyfileobj(response, f)
            return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url}: {exc}")
            if os.path.exists(data_path):
                os.remove(data_path)

    if dataset_name == "Weather":
        try:
            _download_weather_tslib(data_path)
            return
        except Exception as exc:
            errors.append(f"thuml/Time-Series-Library weather: {exc}")

    try:
        _download_time_series_library_folder(data_root)
        discovered_path = _find_downloaded_csv(data_root, os.path.basename(data_path))
        if discovered_path is not None:
            os.makedirs(os.path.dirname(data_path), exist_ok=True)
            if os.path.abspath(discovered_path) != os.path.abspath(data_path):
                shutil.copy2(discovered_path, data_path)
            return
        errors.append(
            f"Downloaded Time-Series-Library folder, but could not find {os.path.basename(data_path)}."
        )
    except Exception as exc:
        errors.append(f"{TIME_SERIES_LIBRARY_DRIVE_FOLDER}: {exc}")

    raise RuntimeError(
        f"Failed to download {dataset_name} dataset to {data_path}.\n"
        "If this is a Google Drive dataset, install gdown with: pip install gdown\n"
        + "\n".join(errors)
    )


def _download_time_series_library_folder(data_root: str) -> None:
    gdown = import_module("gdown")
    print(f"Downloading Time-Series-Library datasets to {data_root}")
    gdown.download_folder(
        TIME_SERIES_LIBRARY_DRIVE_FOLDER,
        output=data_root,
        quiet=False,
        use_cookies=False,
    )


def _download_weather_tslib(data_path: str) -> None:
    huggingface_hub = import_module("huggingface_hub")
    os.makedirs(os.path.dirname(data_path), exist_ok=True)

    print(f"Downloading Weather dataset from THUML Time-Series-Library to {data_path}")
    src = huggingface_hub.hf_hub_download(
        repo_id="thuml/Time-Series-Library",
        filename="weather/weather.csv",
        repo_type="dataset",
    )
    shutil.copy2(src, data_path)


def _find_downloaded_csv(data_root: str, filename: str) -> Optional[str]:
    for root, _, files in os.walk(data_root):
        if filename in files:
            return os.path.join(root, filename)
    return None

