from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy import stats

MODEL_NAMES = {
    "fno": "FNO",
    "deeponet": "DeepONet",
    "gnot": "GNOT",
    "cnn": "CNN",
    "mlp": "MLP",
    "patchtst": "PatchTST",
    "tsmixer": "TSMixer",
}

def values(path, col):
    return pd.read_csv(path)[col].astype(float).to_numpy()

def mean_std(x, scale=1.0):
    x = np.asarray(x, dtype=float) * scale
    return x.mean(), x.std(ddof=0)

def compare(baseline, method, lower_is_better=True, scale=1.0):
    baseline = np.asarray(baseline, dtype=float)
    method = np.asarray(method, dtype=float)
    n = min(len(baseline), len(method))
    baseline = baseline[:n]
    method = method[:n]

    improvement = baseline - method if lower_is_better else method - baseline
    diff_scaled = improvement * scale

    if n > 1:
        sem = stats.sem(diff_scaled)
        ci = stats.t.interval(0.95, n - 1, loc=diff_scaled.mean(), scale=sem)
        paired_p = stats.ttest_rel(method, baseline).pvalue
        welch_p = stats.ttest_ind(method, baseline, equal_var=False).pvalue
        try:
            wilcoxon_p = stats.wilcoxon(improvement, zero_method="wilcox").pvalue
        except ValueError:
            wilcoxon_p = np.nan
        dz = improvement.mean() / improvement.std(ddof=1) if improvement.std(ddof=1) > 0 else np.nan
    else:
        ci = (np.nan, np.nan)
        paired_p = welch_p = wilcoxon_p = dz = np.nan

    return {
        "n": n,
        "improvement_mean": diff_scaled.mean(),
        "improvement_ci95_low": ci[0],
        "improvement_ci95_high": ci[1],
        "paired_t_p": paired_p,
        "welch_t_p": welch_p,
        "wilcoxon_p": wilcoxon_p,
        "effect_size_dz": dz,
    }

def add_row(rows, dataset, pair, branch, metric, comparator_name,
            comparator, ssml, lower_is_better, scale):
    comp_m, comp_s = mean_std(comparator, scale)
    ssml_m, ssml_s = mean_std(ssml, scale)
    stat = compare(comparator, ssml, lower_is_better, scale)

    rows.append({
        "dataset": dataset,
        "pair": pair,
        "branch": branch,
        "metric": metric,
        "comparison": f"SSML vs {comparator_name}",
        "comparator_mean": comp_m,
        "comparator_std": comp_s,
        "ssml_mean": ssml_m,
        "ssml_std": ssml_s,
        **stat,
    })

def collect_operator(rows, root):
    for folder, dataset in [("burgers1d", "Burgers 1D"), ("darcy2d", "Darcy 2D")]:
        d = root / folder
        if not d.exists():
            continue

        for ssml_path in d.glob("experiment_results_*_*.csv"):
            if ssml_path.name.endswith("_dml.csv"):
                continue

            pair_key = ssml_path.stem.replace("experiment_results_", "")
            parts = pair_key.split("_")
            if len(parts) != 2:
                continue

            dml_path = d / f"experiment_results_{pair_key}_dml.csv"
            ssml_df = pd.read_csv(ssml_path)
            dml_df = pd.read_csv(dml_path) if dml_path.exists() else None

            for idx, model in enumerate(parts, start=1):
                base_path = d / f"experiment_results_{model}.csv"
                if not base_path.exists():
                    continue

                branch = MODEL_NAMES.get(model, model)
                pair = "+".join(MODEL_NAMES.get(p, p) for p in parts)
                ssml = ssml_df[f"best{idx}"].astype(float).to_numpy()
                base = values(base_path, "best")

                add_row(
                    rows, dataset, pair, branch,
                    "Rel-L2 x 1e-2", "Independent",
                    base, ssml, lower_is_better=True, scale=100.0,
                )

                if dml_df is not None:
                    dml = dml_df[f"best{idx}"].astype(float).to_numpy()
                    add_row(
                        rows, dataset, pair, branch,
                        "Rel-L2 x 1e-2", "DML",
                        dml, ssml, lower_is_better=True, scale=100.0,
                    )

def collect_cifar(rows, root):
    for folder, dataset in [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100")]:
        d = root / folder
        if not d.exists():
            continue

        for ssml_path in d.glob("experiment_results_*_*.csv"):
            if ssml_path.name.endswith("_dml.csv"):
                continue

            pair_key = ssml_path.stem.replace("experiment_results_", "")
            parts = pair_key.split("_")
            if len(parts) != 2:
                continue

            dml_path = d / f"experiment_results_{pair_key}_dml.csv"
            ssml_df = pd.read_csv(ssml_path)
            dml_df = pd.read_csv(dml_path) if dml_path.exists() else None

            for idx, model in enumerate(parts, start=1):
                base_path = d / f"experiment_results_{model}.csv"
                if not base_path.exists():
                    continue

                branch = MODEL_NAMES.get(model, model)
                pair = "+".join(MODEL_NAMES.get(p, p) for p in parts)
                ssml = ssml_df[f"best{idx}"].astype(float).to_numpy()
                base = values(base_path, "best")

                add_row(rows, dataset, pair, branch, "Accuracy (%)", "Independent",
                        base, ssml, lower_is_better=False, scale=1.0)

                if dml_df is not None:
                    dml = dml_df[f"best{idx}"].astype(float).to_numpy()
                    add_row(rows, dataset, pair, branch, "Accuracy (%)", "DML",
                            dml, ssml, lower_is_better=False, scale=1.0)

def collect_ts(rows, root):
    for dataset in ["ETTh1", "Weather"]:
        d = root / "ts" / dataset
        if not d.exists():
            continue

        baselines = {
            "patchtst": d / "patchtst100.csv",
            "tsmixer": d / "tsmixer100.csv",
        }

        for ssml_path in d.glob("*_ssml100.csv"):
            pair_key = ssml_path.name.replace("_ssml100.csv", "")
            parts = pair_key.split("_")
            if len(parts) != 2:
                continue

            dml_path = d / f"{pair_key}_dml100.csv"
            ssml_df = pd.read_csv(ssml_path)
            dml_df = pd.read_csv(dml_path) if dml_path.exists() else None

            for idx, model in enumerate(parts, start=1):
                base_path = baselines.get(model)
                if base_path is None or not base_path.exists():
                    continue

                branch = MODEL_NAMES.get(model, model)
                pair = "+".join(MODEL_NAMES.get(p, p) for p in parts)
                ssml = ssml_df[f"best_mse{idx}"].astype(float).to_numpy()
                base = values(base_path, "best_mse")

                add_row(rows, dataset, pair, branch, "MSE x 1e-2", "Independent",
                        base, ssml, lower_is_better=True, scale=100.0)

                if dml_df is not None:
                    dml = dml_df[f"best_mse{idx}"].astype(float).to_numpy()
                    add_row(rows, dataset, pair, branch, "MSE x 1e-2", "DML",
                            dml, ssml, lower_is_better=True, scale=100.0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--out", default="analysis/generated/statistical_validation.csv")
    args = parser.parse_args()

    root = Path(args.results_root)
    rows = []

    collect_operator(rows, root)
    collect_cifar(rows, root)
    collect_ts(rows, root)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)

    print(f"saved: {out}")
    print(df[df["dataset"].isin(["Burgers 1D", "Darcy 2D"])].to_string(index=False))

if __name__ == "__main__":
    main()