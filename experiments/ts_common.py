import copy
import os
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import random #수정중

from src.datasets.time_series import TSDatasetName, get_ts_loader
from src.models.time_series import build_ts_model
from src.trainers.time_series import train_pair_ts, train_single_ts, train_timedistill_pair_ts
from src.utils import save_results, set_seed

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

SINGLE_FIELDNAMES = ["best_mse", "best_val", "train_curve", "val_curve", "test_curve"]
PAIR_FIELDNAMES = [
    "best_mse1",
    "best_val1",
    "train_curve1",
    "val_curve1",
    "test_curve1",
    "best_mse2",
    "best_val2",
    "train_curve2",
    "val_curve2",
    "test_curve2",
]

def _capture_rng_state(): #수정중
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state): #수정중
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])

def run_all_ts_experiments(
    seed: int,
    dataset_name: TSDatasetName,
    seq_len: int = 336,
    pred_len: int = 96,
    epochs: int = 100,
    batch_size: int = 64,
    data_root: Optional[str] = None,
    auto_download: bool = True,
    n_vars_limit: Optional[int] = None,
) -> Dict[str, Dict[str, object]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, n_vars = get_ts_loader(
        dataset_name,
        batch_size=batch_size,
        seq_len=seq_len,
        pred_len=pred_len,
        data_root=data_root,
        auto_download=auto_download,
        n_vars_limit=n_vars_limit,
    )

    set_seed(seed)
    init_pt = build_ts_model("PatchTST", n_vars, seq_len, pred_len).to(device)
    init_tm = build_ts_model("TSMixer", n_vars, seq_len, pred_len).to(device)
    criterion = nn.MSELoss()

    result_pt = _run_single(
        copy.deepcopy(init_pt),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/PatchTST/seed{seed}",
    )
    result_tm = _run_single(
        copy.deepcopy(init_tm),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/TSMixer/seed{seed}",
    )

    result_ssml_pt_pt = _run_pair(
        "ssml",
        copy.deepcopy(init_pt),
        copy.deepcopy(init_pt),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/PT+PT_SSML/seed{seed}",
    )
    result_ssml_tm_tm = _run_pair(
        "ssml",
        copy.deepcopy(init_tm),
        copy.deepcopy(init_tm),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/TM+TM_SSML/seed{seed}",
    )
    result_ssml_pt_tm = _run_pair(
        "ssml",
        copy.deepcopy(init_pt),
        copy.deepcopy(init_tm),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/PT+TM_SSML/seed{seed}",
    )
    result_dml_pt_pt = _run_pair(
        "dml",
        copy.deepcopy(init_pt),
        copy.deepcopy(init_pt),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/PT+PT_DML/seed{seed}",
    )
    result_dml_tm_tm = _run_pair(
        "dml",
        copy.deepcopy(init_tm),
        copy.deepcopy(init_tm),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/TM+TM_DML/seed{seed}",
    )
    result_dml_pt_tm = _run_pair(
        "dml",
        copy.deepcopy(init_pt),
        copy.deepcopy(init_tm),
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset_name}/PT+TM_DML/seed{seed}",
    )

    return {
        "solo_pt": result_pt,
        "solo_tm": result_tm,
        "ssml_pt_pt": result_ssml_pt_pt,
        "ssml_tm_tm": result_ssml_tm_tm,
        "ssml_pt_tm": result_ssml_pt_tm,
        "dml_pt_pt": result_dml_pt_pt,
        "dml_tm_tm": result_dml_tm_tm,
        "dml_pt_tm": result_dml_pt_tm,
    }


def run_ts_suite(
    dataset_name: TSDatasetName,
    result_dir: str,
    epochs: int = 100,
    data_root: Optional[str] = None,
    auto_download: bool = True,
) -> None:
    seeds = [0, 1, 2, 3, 4]
    all_results = []

    for seed in tqdm(seeds, desc="seeds"):
        all_results.append(
            run_all_ts_experiments(
                seed,
                dataset_name=dataset_name,
                epochs=epochs,
                batch_size=64,
                data_root=data_root,
                auto_download=auto_download,
            )
        )

    result_groups = {
        "patchtst100.csv": [r["solo_pt"] for r in all_results],
        "tsmixer100.csv": [r["solo_tm"] for r in all_results],
        "patchtst_patchtst_ssml100.csv": [r["ssml_pt_pt"] for r in all_results],
        "tsmixer_tsmixer_ssml100.csv": [r["ssml_tm_tm"] for r in all_results],
        "patchtst_tsmixer_ssml100.csv": [r["ssml_pt_tm"] for r in all_results],
        "patchtst_patchtst_dml100.csv": [r["dml_pt_pt"] for r in all_results],
        "tsmixer_tsmixer_dml100.csv": [r["dml_tm_tm"] for r in all_results],
        "patchtst_tsmixer_dml100.csv": [r["dml_pt_tm"] for r in all_results],
    }

    for filename, results in result_groups.items():
        fieldnames = SINGLE_FIELDNAMES if "patchtst100.csv" == filename or "tsmixer100.csv" == filename else PAIR_FIELDNAMES
        save_results(os.path.join(result_dir, filename), results, fieldnames)

    _print_summary(all_results)
    print("CSV files saved.")


def run_ts_timedistill_suite(
    dataset_name: TSDatasetName,
    result_dir: str,
    epochs: int = 100,
    data_root: Optional[str] = None,
    auto_download: bool = True,
    n_vars_limit: Optional[int] = None,
) -> None:
    seeds = [0, 1, 2, 3, 4]
    result_groups: Dict[str, List[Dict[str, object]]] = {
        "patchtst_patchtst_td100.csv": [],
        "tsmixer_tsmixer_td100.csv": [],
        "patchtst_tsmixer_td100.csv": [],
    }

    for seed in tqdm(seeds, desc="td-seeds"):
        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_loader, val_loader, test_loader, n_vars = get_ts_loader(
            dataset_name,
            batch_size=64,
            seq_len=336,
            pred_len=96,
            data_root=data_root,
            auto_download=auto_download,
            n_vars_limit=n_vars_limit,
        )

        set_seed(seed)
        init_pt = build_ts_model("PatchTST", n_vars, 336, 96).to(device)
        init_tm = build_ts_model("TSMixer", n_vars, 336, 96).to(device)
        criterion = nn.MSELoss()

        student_rng_state = _capture_rng_state() #수정중

        result_pt = _run_single(
            copy.deepcopy(init_pt),
            criterion,
            train_loader,
            val_loader,
            test_loader,
            epochs,
            device,
            f"{dataset_name}/PatchTST_TD_teacher/seed{seed}",
        )
        result_tm = _run_single(
            copy.deepcopy(init_tm),
            criterion,
            train_loader,
            val_loader,
            test_loader,
            epochs,
            device,
            f"{dataset_name}/TSMixer_TD_teacher/seed{seed}",
        )

        teacher_pt = copy.deepcopy(init_pt)
        teacher_pt.load_state_dict(result_pt["best_state"])
        teacher_pt = teacher_pt.to(device).eval()
        teacher_tm = copy.deepcopy(init_tm)
        teacher_tm.load_state_dict(result_tm["best_state"])
        teacher_tm = teacher_tm.to(device).eval()

        # set_seed(seed)
        _restore_rng_state(student_rng_state) #수정중
        result_groups["patchtst_patchtst_td100.csv"].append(
            _run_timedistill_pair(
                copy.deepcopy(init_pt),
                copy.deepcopy(init_pt),
                copy.deepcopy(teacher_pt),
                copy.deepcopy(teacher_pt),
                criterion,
                train_loader,
                val_loader,
                test_loader,
                epochs,
                device,
                f"{dataset_name}/PT+PT_TD/seed{seed}",
            )
        )
        # set_seed(seed)
        _restore_rng_state(student_rng_state) #수정중
        result_groups["tsmixer_tsmixer_td100.csv"].append(
            _run_timedistill_pair(
                copy.deepcopy(init_tm),
                copy.deepcopy(init_tm),
                copy.deepcopy(teacher_tm),
                copy.deepcopy(teacher_tm),
                criterion,
                train_loader,
                val_loader,
                test_loader,
                epochs,
                device,
                f"{dataset_name}/TM+TM_TD/seed{seed}",
            )
        )
        # set_seed(seed)
        _restore_rng_state(student_rng_state) #수정중
        result_groups["patchtst_tsmixer_td100.csv"].append(
            _run_timedistill_pair(
                copy.deepcopy(init_pt),
                copy.deepcopy(init_tm),
                copy.deepcopy(teacher_pt),
                copy.deepcopy(teacher_tm),
                criterion,
                train_loader,
                val_loader,
                test_loader,
                epochs,
                device,
                f"{dataset_name}/PT+TM_TD/seed{seed}",
            )
        )

    for filename, results in result_groups.items():
        save_results(os.path.join(result_dir, filename), results, PAIR_FIELDNAMES)

    print("TimeDistill-style CSV files saved.")


def _run_single(
    model: nn.Module,
    criterion: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    epochs: int,
    device: torch.device,
    desc: str,
) -> Dict[str, object]:
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    return train_single_ts(
        model,
        optimizer,
        scheduler,
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        desc,
    )


def _run_pair(
    mode: str,
    model1: nn.Module,
    model2: nn.Module,
    criterion: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    epochs: int,
    device: torch.device,
    desc: str,
) -> Dict[str, object]:
    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3, weight_decay=1e-4)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=epochs)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=epochs)
    return train_pair_ts(
        mode,
        model1,
        model2,
        optimizer1,
        optimizer2,
        scheduler1,
        scheduler2,
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        desc,
    )


def _run_timedistill_pair(
    model1: nn.Module,
    model2: nn.Module,
    teacher1: nn.Module,
    teacher2: nn.Module,
    criterion: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    epochs: int,
    device: torch.device,
    desc: str,
) -> Dict[str, object]:
    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3, weight_decay=1e-4)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer1, T_max=epochs)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=epochs)
    return train_timedistill_pair_ts(
        model1,
        model2,
        teacher1,
        teacher2,
        optimizer1,
        optimizer2,
        scheduler1,
        scheduler2,
        criterion,
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        desc,
    )


def _print_summary(all_results: List[Dict[str, Dict[str, object]]]) -> None:
    results_patchtst = [r["solo_pt"] for r in all_results]
    results_tsmixer = [r["solo_tm"] for r in all_results]
    results_pt_pt = [r["ssml_pt_pt"] for r in all_results]
    results_tm_tm = [r["ssml_tm_tm"] for r in all_results]
    results_pt_tm = [r["ssml_pt_tm"] for r in all_results]
    results_pt_pt_dml = [r["dml_pt_pt"] for r in all_results]
    results_tm_tm_dml = [r["dml_tm_tm"] for r in all_results]
    results_pt_tm_dml = [r["dml_pt_tm"] for r in all_results]

    print(f"PatchTST solo : {np.mean([r['best_mse'] for r in results_patchtst]):.4f}")
    print(f"TSMixer  solo : {np.mean([r['best_mse'] for r in results_tsmixer]):.4f}")
    print(f"PT+PT SSML PT : {np.mean([r['best_mse1'] for r in results_pt_pt]):.4f}")
    print(f"PT+PT SSML PT : {np.mean([r['best_mse2'] for r in results_pt_pt]):.4f}")
    print(f"TM+TM SSML TM : {np.mean([r['best_mse1'] for r in results_tm_tm]):.4f}")
    print(f"TM+TM SSML TM : {np.mean([r['best_mse2'] for r in results_tm_tm]):.4f}")
    print(f"PT+TM SSML PT : {np.mean([r['best_mse1'] for r in results_pt_tm]):.4f}")
    print(f"PT+TM SSML TM : {np.mean([r['best_mse2'] for r in results_pt_tm]):.4f}")
    print(f"PT+PT DML PT : {np.mean([r['best_mse1'] for r in results_pt_pt_dml]):.4f}")
    print(f"PT+PT DML PT : {np.mean([r['best_mse2'] for r in results_pt_pt_dml]):.4f}")
    print(f"TM+TM DML TM : {np.mean([r['best_mse1'] for r in results_tm_tm_dml]):.4f}")
    print(f"TM+TM DML TM : {np.mean([r['best_mse2'] for r in results_tm_tm_dml]):.4f}")
    print(f"PT+TM DML PT : {np.mean([r['best_mse1'] for r in results_pt_tm_dml]):.4f}")
    print(f"PT+TM DML TM : {np.mean([r['best_mse2'] for r in results_pt_tm_dml]):.4f}")


SWITOKD_PAIR_FIELDNAMES = PAIR_FIELDNAMES + ["expert_mode_curve"]


def run_ts_switokd_suite(
    dataset_name: TSDatasetName,
    result_dir: str,
    epochs: int = 100,
    seeds: Optional[List[int]] = None,
    data_root: Optional[str] = None,
    auto_download: bool = True,
    batch_size: int = 64,
    seq_len: int = 336,
    pred_len: int = 96,
) -> None:
    """SwitOKD on the heterogeneous PatchTST+TSMixer pair.

    Construction mirrors :func:`run_all_ts_experiments` exactly - the same seeding
    order, one shared ``init_pt``/``init_tm`` handed out by ``copy.deepcopy``, and
    the same ``_run_pair`` path - so the run is initialisation-matched with the
    Solo, DML and SSML rows and the paired comparison is licensed.
    """
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    results: List[Dict[str, object]] = []

    for seed in tqdm(seeds, desc="seeds"):
        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        train_loader, val_loader, test_loader, n_vars = get_ts_loader(
            dataset_name,
            batch_size=batch_size,
            seq_len=seq_len,
            pred_len=pred_len,
            data_root=data_root,
            auto_download=auto_download,
        )

        set_seed(seed)
        init_pt = build_ts_model("PatchTST", n_vars, seq_len, pred_len).to(device)
        init_tm = build_ts_model("TSMixer", n_vars, seq_len, pred_len).to(device)
        criterion = nn.MSELoss()

        results.append(
            _run_pair(
                "switokd",
                copy.deepcopy(init_pt),
                copy.deepcopy(init_tm),
                criterion,
                train_loader,
                val_loader,
                test_loader,
                epochs,
                device,
                f"{dataset_name}/PT+TM_SwitOKD/seed{seed}",
            )
        )

    save_results(
        os.path.join(result_dir, "patchtst_tsmixer_switokd100.csv"),
        results,
        SWITOKD_PAIR_FIELDNAMES,
    )
    print("SwitOKD time-series CSV saved.")
