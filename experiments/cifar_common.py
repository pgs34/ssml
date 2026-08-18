import copy
import os
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.datasets.cifar import CIFARDatasetName, get_cifar_dataloaders
from src.image_evaluation import evaluate_accuracy
from src.models.image_factory import ImageModelType, build_image_model
from src.trainers.image import dml_image, studygroup_image, train_one_epoch
from src.utils import save_results, set_seed

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

BASELINE_FIELDNAMES = ["best", "train_curve", "test_curve"]
SSML_FIELDNAMES = ["best1", "train_curve1", "test_curve1", "best2", "train_curve2", "test_curve2"]


def initial_image_model_states(
    dataset_name: CIFARDatasetName,
) -> Dict[ImageModelType, Mapping[str, torch.Tensor]]:
    set_seed(0)
    return {
        "CNN": copy.deepcopy(build_image_model(dataset_name, "CNN").state_dict()),
        "MLP": copy.deepcopy(build_image_model(dataset_name, "MLP").state_dict()),
    }


def dataloader_kwargs(dataset_name: CIFARDatasetName) -> Dict[str, object]:
    if dataset_name == "cifar100":
        return {
            "num_workers": 6,
            "pin_memory": True,
            "persistent_workers": True,
        }
    return {
        "num_workers": 0,
        "pin_memory": False,
        "persistent_workers": False,
    }


def run_image_experiment(
    dataset_name: CIFARDatasetName,
    seed: int,
    model_type: ImageModelType = "CNN",
    epochs: int = 2000,
    initial_state: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_cifar_dataloaders(
        dataset_name,
        seed=seed,
        **dataloader_kwargs(dataset_name),
    )

    model = build_image_model(dataset_name, model_type)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    train_curve = []
    acc_curve = []
    best_acc = 0.0

    for _ in tqdm(range(epochs)):
        train_loss = train_one_epoch(model, optimizer, criterion, train_loader, device)
        acc = evaluate_accuracy(model, test_loader, device)
        train_curve.append(train_loss)
        acc_curve.append(acc)
        best_acc = max(best_acc, acc)

    return {
        "best": best_acc,
        "train_curve": np.array(train_curve),
        "test_curve": np.array(acc_curve),
    }


def run_image_ssml_experiment(
    dataset_name: CIFARDatasetName,
    seed: int,
    model1_type: ImageModelType = "CNN",
    model2_type: ImageModelType = "CNN",
    epochs: int = 2000,
    initial_states: Optional[Mapping[ImageModelType, Mapping[str, torch.Tensor]]] = None,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_cifar_dataloaders(
        dataset_name,
        seed=seed,
        **dataloader_kwargs(dataset_name),
    )

    model1 = build_image_model(dataset_name, model1_type)
    model2 = build_image_model(dataset_name, model2_type)
    if initial_states is not None:
        model1.load_state_dict(initial_states[model1_type])
        model2.load_state_dict(initial_states[model2_type])
    model1 = model1.to(device)
    model2 = model2.to(device)

    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    train_curve1 = []
    acc_curve1 = []
    best_acc1 = 0.0
    train_curve2 = []
    acc_curve2 = []
    best_acc2 = 0.0

    for _ in tqdm(range(epochs)):
        model1, model2, _, _, train_loss1, train_loss2 = studygroup_image(
            model1,
            model2,
            optimizer1,
            optimizer2,
            train_loader,
            device,
            temperature=2.0,
        )
        acc1 = evaluate_accuracy(model1, test_loader, device)
        acc2 = evaluate_accuracy(model2, test_loader, device)

        train_curve1.append(train_loss1)
        acc_curve1.append(acc1)
        best_acc1 = max(best_acc1, acc1)
        train_curve2.append(train_loss2)
        acc_curve2.append(acc2)
        best_acc2 = max(best_acc2, acc2)

    return {
        "best1": best_acc1,
        "train_curve1": np.array(train_curve1),
        "test_curve1": np.array(acc_curve1),
        "best2": best_acc2,
        "train_curve2": np.array(train_curve2),
        "test_curve2": np.array(acc_curve2),
    }


def run_image_dml_experiment(
    dataset_name: CIFARDatasetName,
    seed: int,
    model1_type: ImageModelType = "CNN",
    model2_type: ImageModelType = "CNN",
    epochs: int = 2000,
    initial_states: Optional[Mapping[ImageModelType, Mapping[str, torch.Tensor]]] = None,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_cifar_dataloaders(
        dataset_name,
        seed=seed,
        **dataloader_kwargs(dataset_name),
    )

    model1 = build_image_model(dataset_name, model1_type)
    model2 = build_image_model(dataset_name, model2_type)
    if initial_states is not None:
        model1.load_state_dict(initial_states[model1_type])
        model2.load_state_dict(initial_states[model2_type])
    model1 = model1.to(device)
    model2 = model2.to(device)

    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    train_curve1 = []
    acc_curve1 = []
    best_acc1 = 0.0
    train_curve2 = []
    acc_curve2 = []
    best_acc2 = 0.0

    for _ in tqdm(range(epochs)):
        model1, model2, _, _, train_loss1, train_loss2 = dml_image(
            model1,
            model2,
            optimizer1,
            optimizer2,
            train_loader,
            device,
            alpha=0.5,
            temperature=2.0,
        )
        acc1 = evaluate_accuracy(model1, test_loader, device)
        acc2 = evaluate_accuracy(model2, test_loader, device)

        train_curve1.append(train_loss1)
        acc_curve1.append(acc1)
        best_acc1 = max(best_acc1, acc1)
        train_curve2.append(train_loss2)
        acc_curve2.append(acc2)
        best_acc2 = max(best_acc2, acc2)

    return {
        "best1": best_acc1,
        "train_curve1": np.array(train_curve1),
        "test_curve1": np.array(acc_curve1),
        "best2": best_acc2,
        "train_curve2": np.array(train_curve2),
        "test_curve2": np.array(acc_curve2),
    }


def run_all_image_experiments(
    seed: int,
    dataset_name: CIFARDatasetName,
    epochs: int = 2000,
) -> Dict[str, Dict[str, object]]:
    model_states = initial_image_model_states(dataset_name)
    model_experiments: List[Tuple[str, ImageModelType]] = [
        ("cnn", "CNN"),
        ("mlp", "MLP"),
    ]
    model_pairs: List[Tuple[str, ImageModelType, ImageModelType]] = [
        ("cnn_cnn", "CNN", "CNN"),
        ("cnn_mlp", "CNN", "MLP"),
        ("mlp_mlp", "MLP", "MLP"),
    ]
    results: Dict[str, Dict[str, object]] = {}

    for name, model_type in model_experiments:
        results[f"baseline_{name}"] = run_image_experiment(
            dataset_name,
            seed,
            model_type=model_type,
            epochs=epochs,
            initial_state=model_states[model_type],
        )

    for name, model1_type, model2_type in model_pairs:
        results[f"ssml_{name}"] = run_image_ssml_experiment(
            dataset_name,
            seed,
            model1_type=model1_type,
            model2_type=model2_type,
            epochs=epochs,
            initial_states=model_states,
        )
        results[f"dml_{name}"] = run_image_dml_experiment(
            dataset_name,
            seed,
            model1_type=model1_type,
            model2_type=model2_type,
            epochs=epochs,
            initial_states=model_states,
        )

    return results


def run_baseline_suite(dataset_name: CIFARDatasetName, result_dir: str) -> None:
    seeds = [0, 1, 2, 3, 4]
    experiments: List[Tuple[str, ImageModelType]] = [
        ("cnn", "CNN"),
        ("mlp", "MLP"),
    ]
    model_states = initial_image_model_states(dataset_name)

    for name, model_type in experiments:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_image_experiment(
                    dataset_name,
                    seed,
                    model_type=model_type,
                    epochs=2000,
                    initial_state=model_states[model_type],
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}.csv"),
            results,
            BASELINE_FIELDNAMES,
        )

    print("CSV files saved.")


def run_ssml_suite(dataset_name: CIFARDatasetName, result_dir: str) -> None:
    seeds = [0, 1, 2, 3, 4]
    experiment_pairs: List[Tuple[str, ImageModelType, ImageModelType]] = [
        ("cnn_cnn", "CNN", "CNN"),
        ("cnn_mlp", "CNN", "MLP"),
        ("mlp_mlp", "MLP", "MLP"),
    ]
    model_states = initial_image_model_states(dataset_name)

    for name, model1_type, model2_type in experiment_pairs:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_image_ssml_experiment(
                    dataset_name,
                    seed,
                    model1_type=model1_type,
                    model2_type=model2_type,
                    epochs=2000,
                    initial_states=model_states,
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}.csv"),
            results,
            SSML_FIELDNAMES,
        )

    print("CSV files saved.")


def run_dml_suite(dataset_name: CIFARDatasetName, result_dir: str) -> None:
    seeds = [0, 1, 2, 3, 4]
    experiment_pairs: List[Tuple[str, ImageModelType, ImageModelType]] = [
        ("cnn_cnn", "CNN", "CNN"),
        ("cnn_mlp", "CNN", "MLP"),
        ("mlp_mlp", "MLP", "MLP"),
    ]
    model_states = initial_image_model_states(dataset_name)

    for name, model1_type, model2_type in experiment_pairs:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_image_dml_experiment(
                    dataset_name,
                    seed,
                    model1_type=model1_type,
                    model2_type=model2_type,
                    epochs=2000,
                    initial_states=model_states,
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}_dml.csv"),
            results,
            SSML_FIELDNAMES,
        )

    print("CSV files saved.")


def run_all_image_suites(dataset_name: CIFARDatasetName, result_dir: str) -> None:
    run_baseline_suite(dataset_name, result_dir)
    run_ssml_suite(dataset_name, result_dir)
    run_dml_suite(dataset_name, result_dir)
