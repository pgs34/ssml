"""Explicit, read-only dataset setup for revision experiments."""

from pathlib import Path
import hashlib
import json
import torch
from torch.utils.data import DataLoader, TensorDataset, Subset

from src.paths import ORIGINAL_ROOT, WORKSPACE_ROOT, data_root


def loaders(config):
    dataset, seed = config["dataset"], config["seed"]
    if dataset == "burgers":
        from src.datasets.burgers import get_dataset_loader
        train, test, _, _ = get_dataset_loader("Burgers", batch_size=32, seed=seed)
        return train, None, test, {"resolution": 1024, "train_count": len(train.dataset),
                                   "test_count": len(test.dataset), "data_protocol": "legacy_fixed_1000_100"}
    if dataset == "darcy":
        manifest_path = WORKSPACE_ROOT / "reference/data_protocol.json"
        manifest = json.loads(manifest_path.read_text())
        if config.get("data_protocol") != manifest["protocol"]:
            raise ValueError("This workspace requires the sealed fixed-file Darcy protocol")
        datasets = {}
        for split in ("train", "test"):
            record = manifest["files"][split]
            path = data_root() / record["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise RuntimeError(f"Darcy source file changed: {path}")
            data = torch.load(path, map_location="cpu", weights_only=False)
            indices = torch.tensor(record["selected_indices"], dtype=torch.long)
            datasets[split] = TensorDataset(data["x"][indices].float().unsqueeze(1),
                                           data["y"][indices].float().unsqueeze(1))
        train = DataLoader(datasets["train"], batch_size=16, shuffle=True,
                           generator=torch.Generator().manual_seed(seed))
        test = DataLoader(datasets["test"], batch_size=16, shuffle=False)
        return train, None, test, {
            "resolution": 64, "train_count": len(train.dataset), "test_count": len(test.dataset),
            "data_protocol": manifest["protocol"], "partition_depends_on_seed": False,
            "train_source": manifest["files"]["train"],
            "test_source": manifest["files"]["test"],
            "identical_selected_input_overlap": manifest["identical_selected_input_overlap"],
            "data_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "normalization": manifest["normalization"]}
    if dataset.startswith("cifar"):
        from src.datasets.cifar import get_cifar_dataloaders
        directory = (Path(config["cifar100_root"]).expanduser().resolve() if config.get("cifar100_root") else data_root() / "cifar100") if dataset == "cifar100" else data_root()
        # Data preparation is separate from training. Do not auto-download.
        train, test = get_cifar_dataloaders(dataset, seed, root_dir=str(directory), num_workers=2,
                                           pin_memory=True, persistent_workers=False, download=False)
        return train, None, test, {"train_count": len(train.dataset), "test_count": len(test.dataset),
                                   "subset_seed": 42, "data_protocol": "fixed5000_train_official_test"}
    from src.datasets.time_series import get_ts_loader
    protocol = config.get("data_protocol", "controlled")
    train, val, test, n_vars = get_ts_loader(dataset, batch_size=config.get("batch_size", 64), seq_len=336,
                                            pred_len=96, auto_download=False, protocol=protocol, seed=seed)
    return train, val, test, {"n_vars": n_vars, "train_count": len(train.dataset),
                              "validation_count": len(val.dataset), "test_count": len(test.dataset),
                              "data_protocol": protocol, "scaler_fit_end": train.dataset.train_end,
                              "scaler_mean": train.dataset.scaler_mean.tolist(),
                              "scaler_scale": train.dataset.scaler_scale.tolist(),
                              "validation_interval": val.dataset.interval, "test_interval": test.dataset.interval}
