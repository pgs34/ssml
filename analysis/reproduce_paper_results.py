from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = ROOT / "results"
DEFAULT_TABLE_OUTPUT = ROOT / "analysis" / "generated" / "paper_table_summary.csv"
DEFAULT_FIGURE_OUTPUT_DIR = ROOT
WARMUP_EPOCHS = 5

LINE_STYLE = {
    "solo": {"color": "#555555", "linestyle": "-", "linewidth": 2.0},
    "ssml": {"color": "#4C72B0", "linestyle": "--", "linewidth": 2.0},
    "dml": {"color": "#DD8452", "linestyle": ":", "linewidth": 2.2},
    "td": {"color": "#8172B3", "linestyle": "-.", "linewidth": 2.0},
}
BAR_COLOR_BY_LABEL = {
    "Solo": "#777777",
    "DML": "#DD8452",
    "TD-KD": "#8172B3",
    "SSML (Ours)": "#4C72B0",
}


@dataclass(frozen=True)
class PairData:
    df: pd.DataFrame
    path: Path
    model_column: Dict[str, int]


def parse_curve(value: object) -> np.ndarray:
    if isinstance(value, str):
        return np.asarray(ast.literal_eval(value), dtype=float)
    return np.asarray(value, dtype=float)


def load_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Result file not found: {path}")
    df = pd.read_csv(path)
    for column in df.columns:
        if "curve" in column:
            df[column] = df[column].map(parse_curve)
    return df


def first_existing(paths: Iterable[Path]) -> Path:
    checked: List[str] = []
    for path in paths:
        checked.append(str(path))
        if path.exists():
            return path
    raise FileNotFoundError("None of these result files exists:\n" + "\n".join(checked))


def pair_filenames(stem: str, method: str) -> List[str]:
    if method == "ssml":
        return [
            f"experiment_results_{stem}.csv",
            f"experiment_results_{stem}_ssml.csv",
        ]
    if method == "dml":
        return [f"experiment_results_{stem}_dml.csv"]
    if method == "td":
        return [f"experiment_results_{stem}_td.csv"]
    raise ValueError(f"Unknown method: {method}")


def load_pair_results(
    result_dir: Path,
    method: str,
    models: Tuple[str, str],
    stem: str,
    reverse_stem: Optional[str] = None,
) -> PairData:
    direct_candidates = [result_dir / name for name in pair_filenames(stem, method)]
    direct_path = next((path for path in direct_candidates if path.exists()), None)
    if direct_path is not None:
        return PairData(
            load_results(direct_path),
            direct_path,
            {models[0]: 1, models[1]: 2},
        )

    if reverse_stem is not None:
        reverse_candidates = [result_dir / name for name in pair_filenames(reverse_stem, method)]
        reverse_path = next((path for path in reverse_candidates if path.exists()), None)
        if reverse_path is not None:
            return PairData(
                load_results(reverse_path),
                reverse_path,
                {models[0]: 2, models[1]: 1},
            )

    raise FileNotFoundError(
        "No result file found for "
        f"{method.upper()} {models[0]}+{models[1]} in {result_dir}"
    )


def optional_load_results(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    return load_results(path)


def optional_load_pair_results(
    result_dir: Path,
    method: str,
    models: Tuple[str, str],
    stem: str,
    reverse_stem: Optional[str] = None,
) -> Optional[PairData]:
    try:
        return load_pair_results(result_dir, method, models, stem, reverse_stem)
    except FileNotFoundError:
        return None


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std())


def best_from_column(df: pd.DataFrame, column: str) -> Tuple[float, float]:
    return mean_std(df[column].to_numpy(dtype=float))


def warmup_best(
    df: pd.DataFrame,
    val_column: str,
    test_column: str,
    warmup: int = WARMUP_EPOCHS,
) -> Tuple[float, float]:
    values: List[float] = []
    for _, row in df.iterrows():
        val_curve = parse_curve(row[val_column])
        test_curve = parse_curve(row[test_column])
        start = min(warmup, max(0, len(val_curve) - 1))
        best_idx = int(np.argmin(val_curve[start:])) + start
        values.append(float(test_curve[best_idx]))
    return mean_std(values)


def curve_stats(df: pd.DataFrame, column: str) -> Tuple[np.ndarray, np.ndarray]:
    curves = np.stack(df[column].to_list(), axis=0)
    return curves.mean(axis=0), curves.std(axis=0)


def add_row(
    rows: List[Dict[str, object]],
    dataset: str,
    pair: str,
    metric: str,
    solo: Tuple[float, float],
    dml: Tuple[float, float],
    ssml: Tuple[float, float],
    scale: float,
    higher_is_better: bool,
    td: Optional[Tuple[float, float]] = None,
) -> None:
    solo_m, solo_s = solo
    dml_m, dml_s = dml
    ssml_m, ssml_s = ssml
    if td is None:
        td_m, td_s = np.nan, np.nan
        td_change_label = ""
    else:
        td_m, td_s = td
        if higher_is_better:
            td_change = (ssml_m - td_m) * scale
            td_change_label = f"+{td_change:.2f} pt"
        else:
            td_change = (td_m - ssml_m) / td_m * 100.0
            td_change_label = f"{td_change:.1f}% down"

    if higher_is_better:
        change = (ssml_m - solo_m) * scale
        change_label = f"+{change:.2f} pt"
    else:
        change = (solo_m - ssml_m) / solo_m * 100.0
        change_label = f"{change:.1f}% down"

    rows.append(
        {
            "dataset": dataset,
            "pair": pair,
            "metric": metric,
            "independent_mean": solo_m * scale,
            "independent_std": solo_s * scale,
            "dml_mean": dml_m * scale,
            "dml_std": dml_s * scale,
            "td_mean": td_m * scale,
            "td_std": td_s * scale,
            "ssml_mean": ssml_m * scale,
            "ssml_std": ssml_s * scale,
            "vs_solo": change_label,
            "vs_td": td_change_label,
        }
    )


def build_main_table(results_root: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for dataset, label in [("burgers1d", "Burgers 1D"), ("darcy2d", "Darcy 2D")]:
        result_dir = results_root / dataset
        solo = best_from_column(load_results(result_dir / "experiment_results_fno.csv"), "best")
        ssml = load_pair_results(
            result_dir,
            "ssml",
            ("FNO", "DeepONet"),
            "fno_deeponet",
            reverse_stem="deeponet_fno",
        )
        dml = load_pair_results(
            result_dir,
            "dml",
            ("FNO", "DeepONet"),
            "fno_deeponet",
            reverse_stem="deeponet_fno",
        )
        td = optional_load_pair_results(
            result_dir,
            "td",
            ("FNO", "DeepONet"),
            "fno_deeponet",
            reverse_stem="deeponet_fno",
        )
        add_row(
            rows,
            label,
            "FNO+DON",
            "Rel-L2 x 1e-2",
            solo,
            best_from_column(dml.df, f"best{dml.model_column['FNO']}"),
            best_from_column(ssml.df, f"best{ssml.model_column['FNO']}"),
            scale=100.0,
            higher_is_better=False,
            td=(
                best_from_column(td.df, f"best{td.model_column['FNO']}")
                if td is not None
                else None
            ),
        )

    for dataset in ["cifar10", "cifar100"]:
        result_dir = results_root / dataset
        solo = best_from_column(load_results(result_dir / "experiment_results_cnn.csv"), "best")
        ssml = load_pair_results(
            result_dir,
            "ssml",
            ("CNN", "MLP"),
            "cnn_mlp",
            reverse_stem="mlp_cnn",
        )
        dml = load_pair_results(
            result_dir,
            "dml",
            ("CNN", "MLP"),
            "cnn_mlp",
            reverse_stem="mlp_cnn",
        )
        td = optional_load_pair_results(
            result_dir,
            "td",
            ("CNN", "MLP"),
            "cnn_mlp",
            reverse_stem="mlp_cnn",
        )
        add_row(
            rows,
            dataset.upper(),
            "CNN+MLP",
            "Top-1 Acc. (%)",
            solo,
            best_from_column(dml.df, f"best{dml.model_column['CNN']}"),
            best_from_column(ssml.df, f"best{ssml.model_column['CNN']}"),
            scale=100.0,
            higher_is_better=True,
            td=(
                best_from_column(td.df, f"best{td.model_column['CNN']}")
                if td is not None
                else None
            ),
        )

    for dataset in ["Weather", "ETTh1"]:
        result_dir = results_root / "ts" / dataset
        solo = warmup_best(load_results(result_dir / "patchtst100.csv"), "val_curve", "test_curve")
        ssml = load_results(result_dir / "patchtst_tsmixer_ssml100.csv")
        dml = load_results(result_dir / "patchtst_tsmixer_dml100.csv")
        td = optional_load_results(result_dir / "patchtst_tsmixer_td100.csv")
        add_row(
            rows,
            dataset,
            "PT+TM",
            "MSE x 1e-2",
            solo,
            warmup_best(dml, "val_curve1", "test_curve1"),
            warmup_best(ssml, "val_curve1", "test_curve1"),
            scale=100.0,
            higher_is_better=False,
            td=warmup_best(td, "val_curve1", "test_curve1") if td is not None else None,
        )

    return pd.DataFrame(rows)


def plot_line(
    ax,
    df: pd.DataFrame,
    column: str,
    label: str,
    style_key: str,
    start_epoch: int = 0,
) -> None:
    mean_curve, std_curve = curve_stats(df, column)
    start = min(start_epoch, max(0, len(mean_curve) - 1))
    epochs = np.arange(len(mean_curve))
    style = LINE_STYLE[style_key]
    ax.plot(
        epochs[start:],
        mean_curve[start:],
        label=label,
        color=style["color"],
        linestyle=style["linestyle"],
        linewidth=style["linewidth"],
    )
    ax.fill_between(
        epochs[start:],
        mean_curve[start:] - std_curve[start:],
        mean_curve[start:] + std_curve[start:],
        color=style["color"],
        alpha=0.12,
    )


def finish_curve_figure(fig, axes, title: str, ylabel: str, output_path: Path) -> None:
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_operator_dataset(dataset: str, results_root: Path, figure_dir: Path) -> None:
    result_dir = results_root / dataset
    baselines = {
        "FNO": load_results(result_dir / "experiment_results_fno.csv"),
        "DeepONet": load_results(result_dir / "experiment_results_deeponet.csv"),
    }
    ssml = load_pair_results(
        result_dir,
        "ssml",
        ("FNO", "DeepONet"),
        "fno_deeponet",
        reverse_stem="deeponet_fno",
    )
    dml = load_pair_results(
        result_dir,
        "dml",
        ("FNO", "DeepONet"),
        "fno_deeponet",
        reverse_stem="deeponet_fno",
    )
    td = optional_load_pair_results(
        result_dir,
        "td",
        ("FNO", "DeepONet"),
        "fno_deeponet",
        reverse_stem="deeponet_fno",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, model_name in zip(axes, ["FNO", "DeepONet"]):
        plot_line(ax, baselines[model_name], "test_curve", "Solo", "solo", start_epoch=200)
        plot_line(
            ax,
            dml.df,
            f"test_curve{dml.model_column[model_name]}",
            "DML",
            "dml",
            start_epoch=200,
        )
        if td is not None:
            plot_line(
                ax,
                td.df,
                f"test_curve{td.model_column[model_name]}",
                "TD-KD",
                "td",
                start_epoch=200,
            )
        plot_line(
            ax,
            ssml.df,
            f"test_curve{ssml.model_column[model_name]}",
            "SSML (Ours)",
            "ssml",
            start_epoch=200,
        )
        ax.set_title(model_name)

    output_name = "learning_curves_burgers1d.png" if dataset == "burgers1d" else "learning_curves_darcy2d.png"
    title = f"{dataset}: FNO+DeepONet"
    finish_curve_figure(fig, axes, title, "Relative L2 Error", figure_dir / output_name)


def plot_image_dataset(dataset: str, results_root: Path, figure_dir: Path) -> None:
    result_dir = results_root / dataset
    baselines = {
        "CNN": load_results(result_dir / "experiment_results_cnn.csv"),
        "MLP": load_results(result_dir / "experiment_results_mlp.csv"),
    }
    ssml = load_pair_results(
        result_dir,
        "ssml",
        ("CNN", "MLP"),
        "cnn_mlp",
        reverse_stem="mlp_cnn",
    )
    dml = load_pair_results(
        result_dir,
        "dml",
        ("CNN", "MLP"),
        "cnn_mlp",
        reverse_stem="mlp_cnn",
    )
    td = optional_load_pair_results(
        result_dir,
        "td",
        ("CNN", "MLP"),
        "cnn_mlp",
        reverse_stem="mlp_cnn",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, model_name in zip(axes, ["CNN", "MLP"]):
        plot_line(ax, baselines[model_name], "test_curve", "Solo", "solo")
        plot_line(
            ax,
            dml.df,
            f"test_curve{dml.model_column[model_name]}",
            "DML",
            "dml",
        )
        if td is not None:
            plot_line(
                ax,
                td.df,
                f"test_curve{td.model_column[model_name]}",
                "TD-KD",
                "td",
            )
        plot_line(
            ax,
            ssml.df,
            f"test_curve{ssml.model_column[model_name]}",
            "SSML (Ours)",
            "ssml",
        )
        ax.set_title(model_name)

    finish_curve_figure(
        fig,
        axes,
        f"{dataset.upper()}: CNN+MLP",
        "Top-1 Accuracy",
        figure_dir / f"learning_curves_{dataset}.png",
    )


def plot_time_series_dataset(dataset: str, results_root: Path, figure_dir: Path) -> None:
    result_dir = results_root / "ts" / dataset
    patchtst = load_results(result_dir / "patchtst100.csv")
    tsmixer = load_results(result_dir / "tsmixer100.csv")
    ssml = load_results(result_dir / "patchtst_tsmixer_ssml100.csv")
    dml = load_results(result_dir / "patchtst_tsmixer_dml100.csv")
    td = optional_load_results(result_dir / "patchtst_tsmixer_td100.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, model_name, baseline, branch in [
        (axes[0], "PatchTST", patchtst, 1),
        (axes[1], "TSMixer", tsmixer, 2),
    ]:
        plot_line(ax, baseline, "test_curve", "Solo", "solo")
        plot_line(ax, dml, f"test_curve{branch}", "DML", "dml")
        if td is not None:
            plot_line(ax, td, f"test_curve{branch}", "TD-KD", "td")
        plot_line(ax, ssml, f"test_curve{branch}", "SSML (Ours)", "ssml")
        ax.axvline(WARMUP_EPOCHS, color="#999999", linestyle="-.", linewidth=1.0, alpha=0.8)
        ax.set_title(model_name)

    finish_curve_figure(
        fig,
        axes,
        f"{dataset}: PatchTST+TSMixer",
        "Test MSE",
        figure_dir / f"learning_curves_{dataset}.png",
    )

    plot_time_series_bars(dataset, result_dir, figure_dir)


def plot_time_series_bars(dataset: str, result_dir: Path, figure_dir: Path) -> None:
    patchtst = load_results(result_dir / "patchtst100.csv")
    tsmixer = load_results(result_dir / "tsmixer100.csv")
    pt_pt = load_results(result_dir / "patchtst_patchtst_ssml100.csv")
    tm_tm = load_results(result_dir / "tsmixer_tsmixer_ssml100.csv")
    pt_tm = load_results(result_dir / "patchtst_tsmixer_ssml100.csv")
    pt_tm_dml = load_results(result_dir / "patchtst_tsmixer_dml100.csv")
    pt_tm_td = optional_load_results(result_dir / "patchtst_tsmixer_td100.csv")

    patchtst_stats = [
        ("Solo", warmup_best(patchtst, "val_curve", "test_curve")),
        ("DML", warmup_best(pt_tm_dml, "val_curve1", "test_curve1")),
    ]
    if pt_tm_td is not None:
        patchtst_stats.append(("TD-KD", warmup_best(pt_tm_td, "val_curve1", "test_curve1")))
    patchtst_stats.append(("SSML (Ours)", warmup_best(pt_tm, "val_curve1", "test_curve1")))

    tsmixer_stats = [
        ("Solo", warmup_best(tsmixer, "val_curve", "test_curve")),
        ("DML", warmup_best(pt_tm_dml, "val_curve2", "test_curve2")),
    ]
    if pt_tm_td is not None:
        tsmixer_stats.append(("TD-KD", warmup_best(pt_tm_td, "val_curve2", "test_curve2")))
    tsmixer_stats.append(("SSML (Ours)", warmup_best(pt_tm, "val_curve2", "test_curve2")))

    configs = [
        ("PatchTST", patchtst_stats),
        ("TSMixer", tsmixer_stats),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (title, stats) in zip(axes, configs):
        labels = [item[0] for item in stats]
        means = [item[1][0] for item in stats]
        stds = [item[1][1] for item in stats]
        x = np.arange(len(labels))
        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=4,
            width=0.55,
            color=[BAR_COLOR_BY_LABEL.get(label, "#777777") for label in labels],
            alpha=0.9,
            error_kw={"linewidth": 1.3, "ecolor": "#333333"},
        )
        offset = max(means) * 0.018
        for bar, mean_value, std_value in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                mean_value + std_value + offset,
                f"{mean_value:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel("Best Test MSE (warmup=5)")
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(f"{dataset}: Solo vs DML vs TD-KD vs SSML", fontsize=13)
    fig.tight_layout()
    output_path = figure_dir / f"bar_comparison_{dataset}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def generate_plots(results_root: Path, figure_dir: Path) -> None:
    for dataset in ["burgers1d", "darcy2d"]:
        plot_operator_dataset(dataset, results_root, figure_dir)
    for dataset in ["cifar10", "cifar100"]:
        plot_image_dataset(dataset, results_root, figure_dir)
    for dataset in ["Weather", "ETTh1"]:
        plot_time_series_dataset(dataset, results_root, figure_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce the SSML paper table and figures from saved result CSVs."
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--table-output", type=Path, default=DEFAULT_TABLE_OUTPUT)
    parser.add_argument("--figure-output-dir", type=Path, default=DEFAULT_FIGURE_OUTPUT_DIR)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_main_table(args.results_root)
    args.table_output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table_output, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved summary CSV: {args.table_output}")

    if not args.no_plots:
        generate_plots(args.results_root, args.figure_output_dir)
        print(f"Saved paper figures under: {args.figure_output_dir}")


if __name__ == "__main__":
    main()
