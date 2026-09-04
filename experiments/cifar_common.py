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
from src.trainers.smkd import smkd_image
from src.trainers.switokd import switokd_image
from src.trainers.timedistill import timedistill_image_pair
from src.utils import save_results, set_seed

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

BASELINE_FIELDNAMES = ["best", "train_curve", "test_curve"]
SSML_FIELDNAMES = ["best1", "train_curve1", "test_curve1", "best2", "train_curve2", "test_curve2"]
SWITOKD_FIELDNAMES = SSML_FIELDNAMES + ["expert_mode_curve"]
SMKD_FIELDNAMES = SSML_FIELDNAMES + ["chi_curve", "selected_ratio1_curve", "selected_ratio2_curve"]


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
        "num_workers": 4,
        "pin_memory": True,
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
    best_state = None

    for _ in tqdm(range(epochs)):
        train_loss = train_one_epoch(model, optimizer, criterion, train_loader, device)
        acc = evaluate_accuracy(model, test_loader, device)
        train_curve.append(train_loss)
        acc_curve.append(acc)
        if acc > best_acc:
            best_acc = acc
            best_state = copy.deepcopy(model.state_dict())

    return {
        "best": best_acc,
        "train_curve": np.array(train_curve),
        "test_curve": np.array(acc_curve),
        "best_state": best_state,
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


def run_image_timedistill_experiment(
    dataset_name: CIFARDatasetName,
    seed: int,
    model1_type: ImageModelType = "CNN",
    model2_type: ImageModelType = "CNN",
    epochs: int = 2000,
    initial_states: Optional[Mapping[ImageModelType, Mapping[str, torch.Tensor]]] = None,
    teacher_states: Optional[Mapping[ImageModelType, Mapping[str, torch.Tensor]]] = None,
) -> Dict[str, object]:
    if teacher_states is None:
        raise ValueError("teacher_states must contain solo best checkpoints for TimeDistill-style KD.")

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

    teacher1 = build_image_model(dataset_name, model1_type)
    teacher2 = build_image_model(dataset_name, model2_type)
    teacher1.load_state_dict(teacher_states[model1_type])
    teacher2.load_state_dict(teacher_states[model2_type])
    teacher1 = teacher1.to(device).eval()
    teacher2 = teacher2.to(device).eval()
    for parameter in teacher1.parameters():
        parameter.requires_grad_(False)
    for parameter in teacher2.parameters():
        parameter.requires_grad_(False)

    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    train_curve1 = []
    acc_curve1 = []
    best_acc1 = 0.0
    train_curve2 = []
    acc_curve2 = []
    best_acc2 = 0.0

    for _ in tqdm(range(epochs)):
        model1, model2, _, _, train_loss1, train_loss2 = timedistill_image_pair(
            model1,
            model2,
            teacher1,
            teacher2,
            optimizer1,
            optimizer2,
            train_loader,
            device,
            alpha=0.5,
            logit_weight=0.5,
            scale_weight=0.5,
            frequency_weight=0.05,
            kd_temperature=2.0,
            frequency_temperature=0.5,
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
        ("mlp_cnn", "MLP", "CNN"),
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

    teacher_states: Dict[ImageModelType, Mapping[str, torch.Tensor]] = {
        "CNN": results["baseline_cnn"]["best_state"],
        "MLP": results["baseline_mlp"]["best_state"],
    }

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
        results[f"td_{name}"] = run_image_timedistill_experiment(
            dataset_name,
            seed,
            model1_type=model1_type,
            model2_type=model2_type,
            epochs=epochs,
            initial_states=model_states,
            teacher_states=teacher_states,
        )

    return results


def run_baseline_suite(dataset_name: CIFARDatasetName, result_dir: str, epochs: int = 2000) -> None:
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
                    epochs=epochs,
                    initial_state=model_states[model_type],
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}.csv"),
            results,
            BASELINE_FIELDNAMES,
        )

    print("CSV files saved.")


def run_ssml_suite(dataset_name: CIFARDatasetName, result_dir: str, epochs: int = 2000) -> None:
    seeds = [0, 1, 2, 3, 4]
    experiment_pairs: List[Tuple[str, ImageModelType, ImageModelType]] = [
        ("cnn_cnn", "CNN", "CNN"),
        ("mlp_cnn", "MLP", "CNN"),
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
                    epochs=epochs,
                    initial_states=model_states,
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}.csv"),
            results,
            SSML_FIELDNAMES,
        )

    print("CSV files saved.")


def run_dml_suite(dataset_name: CIFARDatasetName, result_dir: str, epochs: int = 2000) -> None:
    seeds = [0, 1, 2, 3, 4]
    experiment_pairs: List[Tuple[str, ImageModelType, ImageModelType]] = [
        ("cnn_cnn", "CNN", "CNN"),
        ("mlp_cnn", "MLP", "CNN"),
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
                    epochs=epochs,
                    initial_states=model_states,
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}_dml.csv"),
            results,
            SSML_FIELDNAMES,
        )

    print("CSV files saved.")


def run_timedistill_suite(dataset_name: CIFARDatasetName, result_dir: str, epochs: int = 2000) -> None:
    seeds = [0, 1, 2, 3, 4]
    experiment_pairs: List[Tuple[str, ImageModelType, ImageModelType]] = [
        ("cnn_cnn", "CNN", "CNN"),
        ("mlp_cnn", "MLP", "CNN"),
        ("mlp_mlp", "MLP", "MLP"),
    ]
    model_states = initial_image_model_states(dataset_name)
    results_by_pair: Dict[str, List[Dict[str, object]]] = {name: [] for name, _, _ in experiment_pairs}

    for seed in tqdm(seeds):
        teacher_states: Dict[ImageModelType, Mapping[str, torch.Tensor]] = {}
        for _, model_type in [("cnn", "CNN"), ("mlp", "MLP")]:
            teacher_result = run_image_experiment(
                dataset_name,
                seed,
                model_type=model_type,
                epochs=epochs,
                initial_state=model_states[model_type],
            )
            teacher_states[model_type] = teacher_result["best_state"]

        for name, model1_type, model2_type in experiment_pairs:
            results_by_pair[name].append(
                run_image_timedistill_experiment(
                    dataset_name,
                    seed,
                    model1_type=model1_type,
                    model2_type=model2_type,
                    epochs=epochs,
                    initial_states=model_states,
                    teacher_states=teacher_states,
                )
            )

    for name, results in results_by_pair.items():
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}_td.csv"),
            results,
            SSML_FIELDNAMES,
        )

    print("CSV files saved.")


def run_all_image_suites(dataset_name: CIFARDatasetName, result_dir: str, epochs: int = 2000) -> None:
    run_baseline_suite(dataset_name, result_dir, epochs=epochs)
    run_ssml_suite(dataset_name, result_dir, epochs=epochs)
    run_dml_suite(dataset_name, result_dir, epochs=epochs)
    run_timedistill_suite(dataset_name, result_dir, epochs=epochs)


def _num_classes(dataset_name: CIFARDatasetName) -> int:
    return 100 if dataset_name == "cifar100" else 10


def _default_teacher_index(
    model1_type: ImageModelType, model2_type: ImageModelType
) -> int:
    """SwitOKD is asymmetric: the stronger branch plays the teacher.

    The CNN is the stronger solo learner on both CIFAR-10 and CIFAR-100, so it
    takes the teacher role whenever the pair is heterogeneous.
    """
    if model2_type == "CNN" and model1_type != "CNN":
        return 2
    return 1


def run_image_switokd_experiment(
    dataset_name: CIFARDatasetName,
    seed: int,
    model1_type: ImageModelType = "CNN",
    model2_type: ImageModelType = "MLP",
    epochs: int = 2000,
    initial_states: Optional[Mapping[ImageModelType, Mapping[str, torch.Tensor]]] = None,
    teacher_index: Optional[int] = None,
    temperature: float = 1.0,
    alpha: float = 1.0,
    beta: float = 1.0,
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

    if teacher_index is None:
        teacher_index = _default_teacher_index(model1_type, model2_type)
    if teacher_index == 1:
        teacher, student = model1, model2
        optimizer_teacher, optimizer_student = optimizer1, optimizer2
    else:
        teacher, student = model2, model1
        optimizer_teacher, optimizer_student = optimizer2, optimizer1

    train_curve1, acc_curve1, best_acc1 = [], [], 0.0
    train_curve2, acc_curve2, best_acc2 = [], [], 0.0
    expert_curve = []

    for _ in tqdm(range(epochs)):
        student, teacher, _, _, loss_student, loss_teacher, stats = switokd_image(
            student,
            teacher,
            optimizer_student,
            optimizer_teacher,
            train_loader,
            device,
            temperature=temperature,
            alpha=alpha,
            beta=beta,
        )
        if teacher_index == 1:
            train_loss1, train_loss2 = loss_teacher, loss_student
        else:
            train_loss1, train_loss2 = loss_student, loss_teacher

        acc1 = evaluate_accuracy(model1, test_loader, device)
        acc2 = evaluate_accuracy(model2, test_loader, device)

        train_curve1.append(train_loss1)
        acc_curve1.append(acc1)
        best_acc1 = max(best_acc1, acc1)
        train_curve2.append(train_loss2)
        acc_curve2.append(acc2)
        best_acc2 = max(best_acc2, acc2)
        expert_curve.append(stats["expert_mode_ratio"])

    return {
        "best1": best_acc1,
        "train_curve1": np.array(train_curve1),
        "test_curve1": np.array(acc_curve1),
        "best2": best_acc2,
        "train_curve2": np.array(train_curve2),
        "test_curve2": np.array(acc_curve2),
        "expert_mode_curve": np.array(expert_curve),
    }


def run_image_smkd_experiment(
    dataset_name: CIFARDatasetName,
    seed: int,
    model1_type: ImageModelType = "CNN",
    model2_type: ImageModelType = "MLP",
    epochs: int = 2000,
    initial_states: Optional[Mapping[ImageModelType, Mapping[str, torch.Tensor]]] = None,
    eta: float = 2.0,
    b2: float = -8.0,
    label_eps: float = 0.1,
) -> Dict[str, object]:
    """SMKD-P by default; pass ``b2=0.0`` for the static SMKD-S variant."""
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

    num_classes = _num_classes(dataset_name)
    train_curve1, acc_curve1, best_acc1 = [], [], 0.0
    train_curve2, acc_curve2, best_acc2 = [], [], 0.0
    chi_curve, ratio1_curve, ratio2_curve = [], [], []

    for epoch in tqdm(range(epochs)):
        model1, model2, _, _, train_loss1, train_loss2, stats = smkd_image(
            model1,
            model2,
            optimizer1,
            optimizer2,
            train_loader,
            device,
            epoch=epoch,
            total_epochs=epochs,
            num_classes=num_classes,
            eta=eta,
            b2=b2,
            label_eps=label_eps,
        )
        acc1 = evaluate_accuracy(model1, test_loader, device)
        acc2 = evaluate_accuracy(model2, test_loader, device)

        train_curve1.append(train_loss1)
        acc_curve1.append(acc1)
        best_acc1 = max(best_acc1, acc1)
        train_curve2.append(train_loss2)
        acc_curve2.append(acc2)
        best_acc2 = max(best_acc2, acc2)
        chi_curve.append(stats["chi"])
        ratio1_curve.append(stats["selected_ratio1"])
        ratio2_curve.append(stats["selected_ratio2"])

    return {
        "best1": best_acc1,
        "train_curve1": np.array(train_curve1),
        "test_curve1": np.array(acc_curve1),
        "best2": best_acc2,
        "train_curve2": np.array(train_curve2),
        "test_curve2": np.array(acc_curve2),
        "chi_curve": np.array(chi_curve),
        "selected_ratio1_curve": np.array(ratio1_curve),
        "selected_ratio2_curve": np.array(ratio2_curve),
    }


# The manuscript reports the CNN+MLP pair, so that is the default here; pass a
# longer list to cover the homogeneous pairs as well.
DEFAULT_BASELINE_PAIRS: List[Tuple[str, ImageModelType, ImageModelType]] = [
    ("cnn_mlp", "CNN", "MLP"),
]


def run_switokd_suite(
    dataset_name: CIFARDatasetName,
    result_dir: str,
    epochs: int = 2000,
    experiment_pairs: Optional[List[Tuple[str, ImageModelType, ImageModelType]]] = None,
    seeds: Optional[List[int]] = None,
) -> None:
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    experiment_pairs = DEFAULT_BASELINE_PAIRS if experiment_pairs is None else experiment_pairs
    model_states = initial_image_model_states(dataset_name)

    for name, model1_type, model2_type in experiment_pairs:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_image_switokd_experiment(
                    dataset_name,
                    seed,
                    model1_type=model1_type,
                    model2_type=model2_type,
                    epochs=epochs,
                    initial_states=model_states,
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}_switokd.csv"),
            results,
            SWITOKD_FIELDNAMES,
        )

    print("SwitOKD CSV files saved.")


def run_smkd_suite(
    dataset_name: CIFARDatasetName,
    result_dir: str,
    epochs: int = 2000,
    experiment_pairs: Optional[List[Tuple[str, ImageModelType, ImageModelType]]] = None,
    seeds: Optional[List[int]] = None,
    b2: float = -8.0,
) -> None:
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    experiment_pairs = DEFAULT_BASELINE_PAIRS if experiment_pairs is None else experiment_pairs
    model_states = initial_image_model_states(dataset_name)
    suffix = "smkd_p" if b2 != 0.0 else "smkd_s"

    for name, model1_type, model2_type in experiment_pairs:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_image_smkd_experiment(
                    dataset_name,
                    seed,
                    model1_type=model1_type,
                    model2_type=model2_type,
                    epochs=epochs,
                    initial_states=model_states,
                    b2=b2,
                )
            )
        save_results(
            os.path.join(result_dir, f"experiment_results_{name}_{suffix}.csv"),
            results,
            SMKD_FIELDNAMES,
        )

    print(f"{suffix.upper()} CSV files saved.")
