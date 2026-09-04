"""The manuscript's six learning-curve figures, with the new baselines added.

Same six filenames the manuscript includes, same layout and styling as the
repo's own plotting code.  Curves: Solo / DML / SSML as in the paper, plus
TD-KD, SwitOKD and SMKD-P (CIFAR, where the method is defined).
SwitOKD uses the imitation weight 0.5 that this repository's DML and SSML use.
Time-series SwitOKD comes from results/ts_rerun.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from analysis.reproduce_paper_results import (  # noqa: E402
    LINE_STYLE, WARMUP_EPOCHS, PairData, load_results, load_pair_results,
    optional_load_pair_results, optional_load_results, plot_line, finish_curve_figure,
)

OUT = Path(__file__).resolve().parent


def robust_ylim(ax, lo_q=0.5, hi_q=99.0, pad=0.08):
    """Clip to the bulk of the plotted data so one early spike cannot flatten
    every curve (Darcy DeepONet has a transient near epoch 220)."""
    ys = []
    for ln in ax.get_lines():
        d = ln.get_ydata()
        if d is not None and len(d) > 2:
            ys.append(np.asarray(d, float))
    if not ys:
        return
    v = np.concatenate(ys)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return
    lo, hi = np.percentile(v, lo_q), np.percentile(v, hi_q)
    if hi <= lo:
        return
    m = (hi - lo) * pad
    ax.set_ylim(lo - m, hi + m)
LINE_STYLE["switokd"] = {"color": "#1baf7a", "linestyle": (0, (4, 1, 1, 1)), "linewidth": 2.0}
LINE_STYLE["smkd_p"] = {"color": "#e34948", "linestyle": (0, (2, 1)), "linewidth": 2.0}
A05 = ROOT / "results" / "switokd_a05"


def pair(path: Path, models):
    return PairData(load_results(path), path, {models[0]: 1, models[1]: 2}) if path.exists() else None


def stack(d: Path, stem: str):
    fr = [load_results(f) for f in sorted(d.glob(f"{stem}_seed*.csv"))]
    return pd.concat(fr, ignore_index=True) if fr else None


def operator(ds: str) -> None:
    d = ROOT / "results" / ds
    M = ("FNO", "DeepONet")
    solo = {m: load_results(d / f"experiment_results_{m.lower()}.csv") for m in M}
    ssml = load_pair_results(d, "ssml", M, "fno_deeponet", reverse_stem="deeponet_fno")
    dml = load_pair_results(d, "dml", M, "fno_deeponet", reverse_stem="deeponet_fno")
    td = optional_load_pair_results(d, "td", M, "fno_deeponet", reverse_stem="deeponet_fno")
    sw5 = pair(A05 / ("burgers" if ds == "burgers1d" else "darcy") / "experiment_results_fno_deeponet_switokd.csv", M)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, m in zip(axes, M):
        plot_line(ax, solo[m], "test_curve", "Solo", "solo", start_epoch=200)
        plot_line(ax, dml.df, f"test_curve{dml.model_column[m]}", "DML", "dml", start_epoch=200)
        if td:
            plot_line(ax, td.df, f"test_curve{td.model_column[m]}", "TD-KD", "td", start_epoch=200)
        if sw5:
            plot_line(ax, sw5.df, f"test_curve{sw5.model_column[m]}", "SwitOKD", "switokd", start_epoch=200)
        plot_line(ax, ssml.df, f"test_curve{ssml.model_column[m]}", "SSML (Ours)", "ssml", start_epoch=200)
        ax.set_title(m)
        robust_ylim(ax)
    finish_curve_figure(fig, axes, f"{ds}: FNO+DeepONet", "Relative L2 Error",
                        OUT / f"learning_curves_{ds}.png")


def image(ds: str) -> None:
    d = ROOT / "results" / ds
    M = ("CNN", "MLP")
    solo = {m: load_results(d / f"experiment_results_{m.lower()}.csv") for m in M}
    ssml = load_pair_results(d, "ssml", M, "cnn_mlp", reverse_stem="mlp_cnn")
    dml = load_pair_results(d, "dml", M, "cnn_mlp", reverse_stem="mlp_cnn")
    td = optional_load_pair_results(d, "td", M, "cnn_mlp", reverse_stem="mlp_cnn")
    sw5 = pair(A05 / ds / "experiment_results_cnn_mlp_switokd.csv", M)
    sm = pair(d / "experiment_results_cnn_mlp_smkd_p.csv", M)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, m in zip(axes, M):
        plot_line(ax, solo[m], "test_curve", "Solo", "solo")
        plot_line(ax, dml.df, f"test_curve{dml.model_column[m]}", "DML", "dml")
        if td:
            plot_line(ax, td.df, f"test_curve{td.model_column[m]}", "TD-KD", "td")
        if sw5:
            plot_line(ax, sw5.df, f"test_curve{sw5.model_column[m]}", "SwitOKD", "switokd")
        if sm:
            plot_line(ax, sm.df, f"test_curve{sm.model_column[m]}", "SMKD-P", "smkd_p")
        plot_line(ax, ssml.df, f"test_curve{ssml.model_column[m]}", "SSML (Ours)", "ssml")
        ax.set_title(m)
        robust_ylim(ax)
    finish_curve_figure(fig, axes, f"{ds.upper()}: CNN+MLP", "Top-1 Accuracy",
                        OUT / f"learning_curves_{ds}.png")


def time_series(ds: str) -> None:
    """Solo / DML / SSML / TD-KD come from results/ts, the matched-seed runs that
    Table 1 and Table 3 report; SwitOKD comes from results/switokd_a05, which was
    launched from the same initialisations (identical warm-up epochs)."""
    old_dir = ROOT / "results" / "ts" / ds
    pt = load_results(old_dir / "patchtst100.csv")
    tm = load_results(old_dir / "tsmixer100.csv")
    dml = load_results(old_dir / "patchtst_tsmixer_dml100.csv")
    ssml = load_results(old_dir / "patchtst_tsmixer_ssml100.csv")
    sw5 = stack(A05 / ds, "patchtst_tsmixer_switokd100")
    td = optional_load_results(old_dir / "patchtst_tsmixer_td100.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for ax, m, solo, br in [(axes[0], "PatchTST", pt, 1), (axes[1], "TSMixer", tm, 2)]:
        plot_line(ax, solo, "test_curve", "Solo", "solo")
        plot_line(ax, dml, f"test_curve{br}", "DML", "dml")
        if td is not None:
            plot_line(ax, td, f"test_curve{br}", "TD-KD", "td")
        if sw5 is not None:
            plot_line(ax, sw5, f"test_curve{br}", "SwitOKD", "switokd")
        plot_line(ax, ssml, f"test_curve{br}", "SSML (Ours)", "ssml")
        ax.axvline(WARMUP_EPOCHS, color="#999999", linestyle="-.", linewidth=1.0, alpha=0.8)
        ax.set_title(m)
        robust_ylim(ax)
    finish_curve_figure(fig, axes, f"{ds}: PatchTST+TSMixer", "Test MSE",
                        OUT / f"learning_curves_{ds}.png")


if __name__ == "__main__":
    for ds in ["burgers1d", "darcy2d"]:
        operator(ds)
    for ds in ["cifar10", "cifar100"]:
        image(ds)
    for ds in ["ETTh1", "Weather"]:
        time_series(ds)
    for f in sorted(OUT.glob("learning_curves_*.png")):
        print(f"  {f.name}  {f.stat().st_size/1024:.0f} KB")
