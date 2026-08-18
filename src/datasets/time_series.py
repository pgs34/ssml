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

TSDatasetName = Literal["ETTh1", "ETTh2", "ETTm1", "Weather", "Electricity", "Traffic"]

DOWNLOAD_URLS: Dict[TSDatasetName, Tuple[str, ...]] = {
    "ETTh1": ("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",),
    "ETTh2": ("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh2.csv",),
    "ETTm1": ("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv",),
    "Weather": (
        "https://raw.githubusercontent.com/thuml/Time-Series-Library/main/dataset/weather/weather.csv",
        "https://raw.githubusercontent.com/thuml/Autoformer/main/dataset/weather/weather.csv",
    ),
    "Electricity": (),
    "Traffic": (),
}
TIME_SERIES_LIBRARY_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1l51QsKvQPcqILT3DwfjCgx8Dsg2rpjot"
JENA_WEATHER_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"


class TSDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        flag: Literal["train", "val", "test"] = "train",
        seq_len: int = 336,
        pred_len: int = 96,
        scale: bool = True,
        n_vars_limit: Optional[int] = None,
    ) -> None:
        if flag not in ["train", "val", "test"]:
            raise ValueError("flag must be one of train, val, or test.")

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.scale = scale

        df = pd.read_csv(data_path)
        if "date" in df.columns:
            df = df.drop(columns=["date"])

        data = df.values.astype(np.float32)
        if n_vars_limit is not None:
            data = data[:, :n_vars_limit]

        total_len = len(data)
        borders = {
            "train": (0, int(total_len * 0.6)),
            "val": (int(total_len * 0.6), int(total_len * 0.8)),
            "test": (int(total_len * 0.8), total_len),
        }
        start, end = borders[flag]

        if scale:
            scaler = StandardScaler()
            scaler.fit(data[: int(total_len * 0.7)])
            data = scaler.transform(data)

        self.data = data[start:end]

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
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    if data_root is None:
        data_root = os.environ.get("TS_DATA_ROOT", "./data")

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
        )
        loaders[flag] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(flag == "train"),
            num_workers=2,
            pin_memory=True,
            drop_last=(flag == "train"),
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
            _download_jena_weather(data_path)
            return
        except Exception as exc:
            errors.append(f"{JENA_WEATHER_URL}: {exc}")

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


def _find_downloaded_csv(data_root: str, filename: str) -> Optional[str]:
    for root, _, files in os.walk(data_root):
        if filename in files:
            return os.path.join(root, filename)
    return None


def _download_jena_weather(data_path: str) -> None:
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    zip_path = f"{data_path}.zip"
    extracted_csv = "jena_climate_2009_2016.csv"

    print(f"Downloading Weather dataset from Jena climate archive to {data_path}")
    with urllib.request.urlopen(JENA_WEATHER_URL, timeout=120) as response:
        with open(zip_path, "wb") as f:
            shutil.copyfileobj(response, f)

    try:
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(extracted_csv) as source:
                df = pd.read_csv(source)
        if "Date Time" in df.columns:
            df = df.rename(columns={"Date Time": "date"})
        df.to_csv(data_path, index=False)
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)
