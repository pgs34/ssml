"""Figure 5: SSML sensitivity to the forecasting margin tau and the warmup length.

Reads the per-run sweep records checked in under ``results/`` and redraws the
2x2 panel of the manuscript: one row per dataset, margin sweep on the left and
warmup sweep on the right, one curve per branch.  Each point is the mean
last-10-epoch test MSE over the two sweep seeds; the band is one standard
deviation; the dotted vertical line marks the shared configuration used in the
main experiments (tau = 0.005, T_warmup = 5).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

DATASETS = ["ETTh1", "Weather"]
SWEEPS = [
    ("tau", "tau", r"margin $\tau$", 0.005),
    ("warmup", "warmup", r"warmup length $T_{\mathrm{warmup}}$", 5),
]
BRANCHES = [
    ("last10_mean_patchtst", "PatchTST", "tab:blue", "o"),
    ("last10_mean_tsmixer", "TSMixer", "tab:orange", "s"),
]


def sweep_frame(dataset: str, sweep: str) -> pd.DataFrame:
    path = ROOT / "results" / f"ts_sensitivity_{sweep}_{dataset.lower()}_50ep_stats.csv"
    return pd.read_csv(path)


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.2))

    for row, dataset in enumerate(DATASETS):
        row_lo, row_hi = float("inf"), float("-inf")
        for col, (sweep, x_col, x_label, shared) in enumerate(SWEEPS):
            ax = axes[row][col]
            df = sweep_frame(dataset, sweep)

            for value_col, label, color, marker in BRANCHES:
                grouped = df.groupby(x_col)[value_col]
                mean, std = grouped.mean(), grouped.std(ddof=0)
                ax.plot(mean.index, mean.values, marker=marker, color=color, label=label)
                ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.18)
                row_lo = min(row_lo, float((mean - std).min()))
                row_hi = max(row_hi, float((mean + std).max()))

            ax.axvline(shared, color="gray", linestyle=":", linewidth=1.0)
            ax.set_xlabel(x_label)
            ax.grid(alpha=0.25)
            ax.legend()
            if col == 0:
                ax.set_ylabel(f"{dataset}\nlast-10-epoch test MSE")

        # both sweeps of a dataset share a y-range, as in the manuscript figure
        pad = 0.04 * (row_hi - row_lo)
        for ax in axes[row]:
            ax.set_ylim(row_lo - pad, row_hi + pad)

    fig.tight_layout()
    out = OUT / "sensitivity_forecasting.png"
    fig.savefig(out, dpi=200)
    print("saved:", out)


if __name__ == "__main__":
    main()
