import argparse
import os
from typing import Dict, List

import numpy as np
from tqdm import tqdm

from experiments.operator_common import PAIR_FIELDNAMES, run_operator_ssml_experiment
from src.utils import save_results


def summarize(results: List[Dict[str, object]]) -> None:
    fno = np.asarray([r["best1"] for r in results], dtype=float)
    deeponet = np.asarray([r["best2"] for r in results], dtype=float)
    print("Fixed-loss SSML rerun summary")
    print(f"FNO      : {fno.mean():.6f} ± {fno.std():.6f}")
    print(f"DeepONet : {deeponet.mean():.6f} ± {deeponet.std():.6f}")
    print(f"FNO x1e-2: {fno.mean() * 100:.4f} ± {fno.std() * 100:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rerun only the paper's FNO+DeepONet operator SSML experiment."
    )
    parser.add_argument(
        "--dataset",
        choices=["burgers", "darcy"],
        required=True,
        help="Operator dataset to rerun.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Training epochs per seed. Use a small value for a smoke test.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="Seeds to run.",
    )
    parser.add_argument(
        "--output-root",
        default="results/operator_rerun_fixed",
        help="Directory where rerun CSVs are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = "burgers1d" if args.dataset == "burgers" else "darcy2d"
    output_dir = os.path.join(args.output_root, dataset_dir)
    output_path = os.path.join(output_dir, "experiment_results_fno_deeponet.csv")

    results: List[Dict[str, object]] = []
    for seed in tqdm(args.seeds, desc=f"{args.dataset} FNO+DeepONet SSML"):
        results.append(
            run_operator_ssml_experiment(
                args.dataset,
                seed,
                model1_type="FNO",
                model2_type="DeepONet",
                epochs=args.epochs,
            )
        )

    save_results(output_path, results, PAIR_FIELDNAMES)
    print(f"Saved: {output_path}")
    summarize(results)


if __name__ == "__main__":
    main()
