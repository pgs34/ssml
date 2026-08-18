from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Result file not found: {path}")
    df = pd.read_csv(path)
    for column in df.columns:
        if "curve" in column:
            df[column] = df[column].map(lambda value: np.asarray(ast.literal_eval(value), dtype=float))
    return df


def mean_std(df: pd.DataFrame, column: str) -> tuple[float, float]:
    values = df[column].to_numpy(dtype=float)
    return float(values.mean()), float(values.std())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare paper operator CSVs with fixed-loss reruns.")
    parser.add_argument("--dataset", choices=["burgers1d", "darcy2d"], required=True)
    parser.add_argument("--model-column", choices=["best1", "best2"], default="best1")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--rerun-root", type=Path, default=ROOT / "results" / "operator_rerun_fixed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    old_path = args.results_root / args.dataset / "experiment_results_fno_deeponet.csv"
    new_path = args.rerun_root / args.dataset / "experiment_results_fno_deeponet.csv"

    old_mean, old_std = mean_std(load_csv(old_path), args.model_column)
    new_mean, new_std = mean_std(load_csv(new_path), args.model_column)
    delta = new_mean - old_mean

    print(f"Dataset: {args.dataset}")
    print(f"Column : {args.model_column} ({'FNO' if args.model_column == 'best1' else 'DeepONet'})")
    print(f"Paper CSV       : {old_mean:.6f} ± {old_std:.6f} ({old_mean * 100:.4f} ± {old_std * 100:.4f} x1e-2)")
    print(f"Fixed-loss rerun: {new_mean:.6f} ± {new_std:.6f} ({new_mean * 100:.4f} ± {new_std * 100:.4f} x1e-2)")
    print(f"Delta           : {delta:+.6f} ({delta * 100:+.4f} x1e-2)")


if __name__ == "__main__":
    main()
