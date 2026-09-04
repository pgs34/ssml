import copy
import os
from typing import Dict, List, Literal, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.burgers import get_dataset_loader as get_burgers_dataset_loader
from src.datasets.darcy import get_dataset_loader as get_darcy_dataset_loader
from src.evaluation import evaluate
from src.models.factory import ModelType, ProblemType, build_model
from src.trainers.dml import dml
from src.trainers.finetune import fine_tune
from src.trainers.studygroup import studygroup
from src.trainers.switokd import switokd_regression
from src.trainers.timedistill import timedistill_regression_pair
from src.utils import save_results, set_seed

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

OperatorDatasetName = Literal["burgers", "darcy"]

BASELINE_FIELDNAMES = ["best", "train_curve", "test_curve"]
PAIR_FIELDNAMES = ["best1", "train_curve1", "test_curve1", "best2", "train_curve2", "test_curve2"]
SWITOKD_PAIR_FIELDNAMES = PAIR_FIELDNAMES + ["expert_mode_curve"]

# Solo accuracy ranks FNO > DeepONet > GNOT on both operator benchmarks, and
# SwitOKD is asymmetric, so the stronger architecture takes the teacher role.
OPERATOR_STRENGTH_ORDER: List[ModelType] = ["FNO", "DeepONet", "GNOT"]

MODEL_EXPERIMENTS: List[Tuple[str, ModelType]] = [
    ("fno", "FNO"),
    ("deeponet", "DeepONet"),
    ("gnot", "GNOT"),
]
MODEL_PAIRS: List[Tuple[str, ModelType, ModelType]] = [
    ("fno_fno", "FNO", "FNO"),
    ("deeponet_fno", "DeepONet", "FNO"),
    ("gnot_fno", "GNOT", "FNO"),
    ("deeponet_deeponet", "DeepONet", "DeepONet"),
    ("gnot_deeponet", "GNOT", "DeepONet"),
    ("gnot_gnot", "GNOT", "GNOT"),
]


def _problem_name(dataset_name: OperatorDatasetName) -> ProblemType:
    return "darcy" if dataset_name == "darcy" else "burgers"


def _resolution(dataset_name: OperatorDatasetName) -> int:
    return 64 if dataset_name == "darcy" else 1024


def _batch_size(dataset_name: OperatorDatasetName) -> int:
    return 16 if dataset_name == "darcy" else 32


def _loaders(dataset_name: OperatorDatasetName, seed: int) -> Tuple[DataLoader, DataLoader]:
    if dataset_name == "darcy":
        train_loader, test_loader, _, _ = get_darcy_dataset_loader(
            "DarcyFlow",
            batch_size=_batch_size(dataset_name),
            seed=seed,
        )
        return train_loader, test_loader

    train_loader, test_loader, _, _ = get_burgers_dataset_loader(
        "Burgers",
        batch_size=_batch_size(dataset_name),
        seed=seed,
    )
    return train_loader, test_loader


def initial_operator_model_states(
    dataset_name: OperatorDatasetName,
) -> Dict[ModelType, Mapping[str, torch.Tensor]]:
    set_seed(0)
    problem = _problem_name(dataset_name)
    resolution = _resolution(dataset_name)
    return {
        "FNO": copy.deepcopy(build_model("FNO", problem=problem, resolution=resolution).state_dict()),
        "DeepONet": copy.deepcopy(
            build_model("DeepONet", problem=problem, resolution=resolution).state_dict()
        ),
        "GNOT": copy.deepcopy(build_model("GNOT", problem=problem, resolution=resolution).state_dict()),
    }


def run_operator_baseline_experiment(
    dataset_name: OperatorDatasetName,
    seed: int,
    model_type: ModelType = "FNO",
    epochs: int = 1000,
    initial_state: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = _loaders(dataset_name, seed)

    model = build_model(model_type, problem=_problem_name(dataset_name), resolution=_resolution(dataset_name))
    if initial_state is not None:
        model.load_state_dict(initial_state)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    train_curve = []
    test_curve = []
    best_test = float("inf")
    best_state = None

    for _ in tqdm(range(epochs)):
        model, _, train_loss = fine_tune(
            model,
            optimizer,
            criterion,
            train_loader,
            lr=1e-3,
            device=device,
        )
        test_error = evaluate(model, test_loader, device)
        train_curve.append(train_loss)
        test_curve.append(test_error)
        if test_error < best_test:
            best_test = test_error
            best_state = copy.deepcopy(model.state_dict())

    return {
        "best": best_test,
        "train_curve": np.array(train_curve),
        "test_curve": np.array(test_curve),
        "best_state": best_state,
    }


def run_operator_ssml_experiment(
    dataset_name: OperatorDatasetName,
    seed: int,
    model1_type: ModelType = "FNO",
    model2_type: ModelType = "FNO",
    epochs: int = 1000,
    initial_states: Optional[Mapping[ModelType, Mapping[str, torch.Tensor]]] = None,
) -> Dict[str, object]:
    return _run_operator_pair_experiment(
        dataset_name,
        seed,
        model1_type,
        model2_type,
        epochs,
        initial_states,
        method="ssml",
    )


def run_operator_dml_experiment(
    dataset_name: OperatorDatasetName,
    seed: int,
    model1_type: ModelType = "FNO",
    model2_type: ModelType = "FNO",
    epochs: int = 1000,
    initial_states: Optional[Mapping[ModelType, Mapping[str, torch.Tensor]]] = None,
) -> Dict[str, object]:
    return _run_operator_pair_experiment(
        dataset_name,
        seed,
        model1_type,
        model2_type,
        epochs,
        initial_states,
        method="dml",
    )


def run_operator_timedistill_experiment(
    dataset_name: OperatorDatasetName,
    seed: int,
    model1_type: ModelType = "FNO",
    model2_type: ModelType = "FNO",
    epochs: int = 1000,
    initial_states: Optional[Mapping[ModelType, Mapping[str, torch.Tensor]]] = None,
    teacher_states: Optional[Mapping[ModelType, Mapping[str, torch.Tensor]]] = None,
) -> Dict[str, object]:
    if teacher_states is None:
        raise ValueError("teacher_states must contain solo best checkpoints for TimeDistill-style KD.")

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = _loaders(dataset_name, seed)
    problem = _problem_name(dataset_name)
    resolution = _resolution(dataset_name)

    model1 = build_model(model1_type, problem=problem, resolution=resolution)
    model2 = build_model(model2_type, problem=problem, resolution=resolution)
    if initial_states is not None:
        model1.load_state_dict(initial_states[model1_type])
        model2.load_state_dict(initial_states[model2_type])
    model1 = model1.to(device)
    model2 = model2.to(device)

    teacher1 = build_model(model1_type, problem=problem, resolution=resolution)
    teacher2 = build_model(model2_type, problem=problem, resolution=resolution)
    teacher1.load_state_dict(teacher_states[model1_type])
    teacher2.load_state_dict(teacher_states[model2_type])
    teacher1 = teacher1.to(device).eval()
    teacher2 = teacher2.to(device).eval()
    for parameter in teacher1.parameters():
        parameter.requires_grad_(False)
    for parameter in teacher2.parameters():
        parameter.requires_grad_(False)

    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3, weight_decay=1e-4)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    train_curve1 = []
    test_curve1 = []
    best_test1 = float("inf")
    train_curve2 = []
    test_curve2 = []
    best_test2 = float("inf")

    for _ in tqdm(range(epochs)):
        model1, model2, _, _, train_loss1, train_loss2 = timedistill_regression_pair(
            model1,
            model2,
            teacher1,
            teacher2,
            optimizer1,
            optimizer2,
            criterion,
            train_loader,
            device,
            alpha=0.5,
            scale_weight=0.5,
            frequency_weight=0.05,
            frequency_temperature=0.5,
        )

        test_error1 = evaluate(model1, test_loader, device)
        test_error2 = evaluate(model2, test_loader, device)
        train_curve1.append(train_loss1)
        test_curve1.append(test_error1)
        best_test1 = min(best_test1, test_error1)
        train_curve2.append(train_loss2)
        test_curve2.append(test_error2)
        best_test2 = min(best_test2, test_error2)

    return {
        "best1": best_test1,
        "train_curve1": np.array(train_curve1),
        "test_curve1": np.array(test_curve1),
        "best2": best_test2,
        "train_curve2": np.array(train_curve2),
        "test_curve2": np.array(test_curve2),
    }


def run_all_operator_experiments(
    seed: int,
    dataset_name: OperatorDatasetName,
    epochs: int = 1000,
) -> Dict[str, Dict[str, object]]:
    model_states = initial_operator_model_states(dataset_name)
    results: Dict[str, Dict[str, object]] = {}

    for name, model_type in MODEL_EXPERIMENTS:
        results[f"baseline_{name}"] = run_operator_baseline_experiment(
            dataset_name,
            seed,
            model_type=model_type,
            epochs=epochs,
            initial_state=model_states[model_type],
        )

    for name, model1_type, model2_type in MODEL_PAIRS:
        results[f"ssml_{name}"] = run_operator_ssml_experiment(
            dataset_name,
            seed,
            model1_type=model1_type,
            model2_type=model2_type,
            epochs=epochs,
            initial_states=model_states,
        )
        results[f"dml_{name}"] = run_operator_dml_experiment(
            dataset_name,
            seed,
            model1_type=model1_type,
            model2_type=model2_type,
            epochs=epochs,
            initial_states=model_states,
        )

    return results


def _run_operator_pair_experiment(
    dataset_name: OperatorDatasetName,
    seed: int,
    model1_type: ModelType,
    model2_type: ModelType,
    epochs: int,
    initial_states: Optional[Mapping[ModelType, Mapping[str, torch.Tensor]]],
    method: Literal["ssml", "dml", "switokd"],
) -> Dict[str, object]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = _loaders(dataset_name, seed)
    problem = _problem_name(dataset_name)
    resolution = _resolution(dataset_name)

    model1 = build_model(model1_type, problem=problem, resolution=resolution)
    model2 = build_model(model2_type, problem=problem, resolution=resolution)
    if initial_states is not None:
        model1.load_state_dict(initial_states[model1_type])
        model2.load_state_dict(initial_states[model2_type])
    model1 = model1.to(device)
    model2 = model2.to(device)

    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3, weight_decay=1e-4)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    distillation_loss_fn = nn.MSELoss()

    train_curve1 = []
    test_curve1 = []
    best_test1 = float("inf")
    train_curve2 = []
    test_curve2 = []
    best_test2 = float("inf")

    if method == "switokd":
        teacher_index = _default_operator_teacher_index(model1_type, model2_type)
        if teacher_index == 1:
            teacher, student = model1, model2
            optimizer_teacher, optimizer_student = optimizer1, optimizer2
        else:
            teacher, student = model2, model1
            optimizer_teacher, optimizer_student = optimizer2, optimizer1
    expert_curve = []

    for _ in tqdm(range(epochs)):
        if method == "switokd":
            student, teacher, _, _, loss_student, loss_teacher, stats = switokd_regression(
                student,
                teacher,
                optimizer_student,
                optimizer_teacher,
                criterion,
                train_loader,
                device=device,
            )
            if teacher_index == 1:
                train_loss1, train_loss2 = loss_teacher, loss_student
            else:
                train_loss1, train_loss2 = loss_student, loss_teacher
            expert_curve.append(stats["expert_mode_ratio"])
        elif method == "ssml":
            model1, model2, _, _, train_loss1, train_loss2 = studygroup(
                model1,
                model2,
                optimizer1,
                optimizer2,
                criterion,
                train_loader,
                lr=1e-3,
                device=device,
            )
        else:
            model1, model2, _, _, train_loss1, train_loss2 = dml(
                model1,
                model2,
                optimizer1,
                optimizer2,
                criterion,
                distillation_loss_fn,
                train_loader,
                device=device,
                alpha=0.5,
            )

        test_error1 = evaluate(model1, test_loader, device)
        test_error2 = evaluate(model2, test_loader, device)
        train_curve1.append(train_loss1)
        test_curve1.append(test_error1)
        best_test1 = min(best_test1, test_error1)
        train_curve2.append(train_loss2)
        test_curve2.append(test_error2)
        best_test2 = min(best_test2, test_error2)

    result: Dict[str, object] = {
        "best1": best_test1,
        "train_curve1": np.array(train_curve1),
        "test_curve1": np.array(test_curve1),
        "best2": best_test2,
        "train_curve2": np.array(train_curve2),
        "test_curve2": np.array(test_curve2),
    }
    if method == "switokd":
        result["expert_mode_curve"] = np.array(expert_curve)
    return result


def run_operator_baseline_suite(
    dataset_name: OperatorDatasetName,
    result_dir: str,
    epochs: int = 1000,
) -> None:
    seeds = [0, 1, 2, 3, 4]
    model_states = initial_operator_model_states(dataset_name)

    for name, model_type in MODEL_EXPERIMENTS:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_operator_baseline_experiment(
                    dataset_name,
                    seed,
                    model_type=model_type,
                    epochs=epochs,
                    initial_state=model_states[model_type],
                )
            )
        save_results(os.path.join(result_dir, f"experiment_results_{name}.csv"), results, BASELINE_FIELDNAMES)


def run_operator_ssml_suite(
    dataset_name: OperatorDatasetName,
    result_dir: str,
    epochs: int = 1000,
) -> None:
    seeds = [0, 1, 2, 3, 4]
    model_states = initial_operator_model_states(dataset_name)

    for name, model1_type, model2_type in MODEL_PAIRS:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_operator_ssml_experiment(
                    dataset_name,
                    seed,
                    model1_type=model1_type,
                    model2_type=model2_type,
                    epochs=epochs,
                    initial_states=model_states,
                )
            )
        save_results(os.path.join(result_dir, f"experiment_results_{name}.csv"), results, PAIR_FIELDNAMES)


def run_operator_dml_suite(
    dataset_name: OperatorDatasetName,
    result_dir: str,
    epochs: int = 1000,
) -> None:
    seeds = [0, 1, 2, 3, 4]
    model_states = initial_operator_model_states(dataset_name)

    for name, model1_type, model2_type in MODEL_PAIRS:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_operator_dml_experiment(
                    dataset_name,
                    seed,
                    model1_type=model1_type,
                    model2_type=model2_type,
                    epochs=epochs,
                    initial_states=model_states,
                )
            )
        save_results(os.path.join(result_dir, f"experiment_results_{name}_dml.csv"), results, PAIR_FIELDNAMES)


def run_operator_timedistill_suite(
    dataset_name: OperatorDatasetName,
    result_dir: str,
    epochs: int = 1000,
) -> None:
    seeds = [0, 1, 2, 3, 4]
    model_states = initial_operator_model_states(dataset_name)
    results_by_pair: Dict[str, List[Dict[str, object]]] = {name: [] for name, _, _ in MODEL_PAIRS}

    for seed in tqdm(seeds):
        teacher_states: Dict[ModelType, Mapping[str, torch.Tensor]] = {}
        for _, model_type in MODEL_EXPERIMENTS:
            teacher_result = run_operator_baseline_experiment(
                dataset_name,
                seed,
                model_type=model_type,
                epochs=epochs,
                initial_state=model_states[model_type],
            )
            teacher_states[model_type] = teacher_result["best_state"]

        for name, model1_type, model2_type in MODEL_PAIRS:
            results_by_pair[name].append(
                run_operator_timedistill_experiment(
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
        save_results(os.path.join(result_dir, f"experiment_results_{name}_td.csv"), results, PAIR_FIELDNAMES)

    print("TimeDistill-style CSV files saved.")


def run_all_operator_suites(
    dataset_name: OperatorDatasetName,
    result_dir: str,
    epochs: int = 1000,
) -> None:
    run_operator_baseline_suite(dataset_name, result_dir, epochs=epochs)
    run_operator_ssml_suite(dataset_name, result_dir, epochs=epochs)
    run_operator_dml_suite(dataset_name, result_dir, epochs=epochs)
    print("CSV files saved.")


def _default_operator_teacher_index(
    model1_type: ModelType, model2_type: ModelType
) -> int:
    """Index (1 or 2) of the branch that plays SwitOKD's teacher."""
    rank1 = OPERATOR_STRENGTH_ORDER.index(model1_type)
    rank2 = OPERATOR_STRENGTH_ORDER.index(model2_type)
    return 2 if rank2 < rank1 else 1


def run_operator_switokd_experiment(
    dataset_name: OperatorDatasetName,
    seed: int,
    model1_type: ModelType = "FNO",
    model2_type: ModelType = "DeepONet",
    epochs: int = 1000,
    initial_states: Optional[Mapping[ModelType, Mapping[str, torch.Tensor]]] = None,
) -> Dict[str, object]:
    return _run_operator_pair_experiment(
        dataset_name,
        seed,
        model1_type,
        model2_type,
        epochs,
        initial_states,
        method="switokd",
    )


def run_operator_switokd_suite(
    dataset_name: OperatorDatasetName,
    result_dir: str,
    epochs: int = 1000,
    model_pairs: Optional[List[Tuple[str, ModelType, ModelType]]] = None,
    seeds: Optional[List[int]] = None,
) -> None:
    """SwitOKD on the operator pairs.

    Defaults to the FNO+DeepONet pair reported in the main table; pass
    ``MODEL_PAIRS`` to cover the full grid.
    """
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    model_pairs = [("fno_deeponet", "FNO", "DeepONet")] if model_pairs is None else model_pairs
    model_states = initial_operator_model_states(dataset_name)

    for name, model1_type, model2_type in model_pairs:
        results: List[Dict[str, object]] = []
        for seed in tqdm(seeds):
            results.append(
                run_operator_switokd_experiment(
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
            SWITOKD_PAIR_FIELDNAMES,
        )

    print("SwitOKD operator CSV files saved.")
