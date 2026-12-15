import argparse, copy, os
import pandas as pd
import torch
import torch.nn as nn
import numpy as np

from src.datasets.time_series import get_ts_loader
from src.models.time_series import build_ts_model
from src.trainers.time_series import train_pair_ts
from src.utils import set_seed

def run_one(dataset, seed, tau, warmup, epochs):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, n_vars = get_ts_loader(
        dataset,
        batch_size=64,
        seq_len=336,
        pred_len=96,
        auto_download=True,
    )

    set_seed(seed)
    pt = build_ts_model("PatchTST", n_vars, 336, 96).to(device)
    tm = build_ts_model("TSMixer", n_vars, 336, 96).to(device)

    opt1 = torch.optim.Adam(pt.parameters(), lr=1e-3, weight_decay=1e-4)
    opt2 = torch.optim.Adam(tm.parameters(), lr=1e-3, weight_decay=1e-4)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs)

    result = train_pair_ts(
        "ssml",
        pt,
        tm,
        opt1,
        opt2,
        sch1,
        sch2,
        nn.MSELoss(),
        train_loader,
        val_loader,
        test_loader,
        epochs,
        device,
        f"{dataset}/PT+TM/tau={tau}/warmup={warmup}/seed={seed}",
        warmup_epochs=warmup,
        margin=tau,
    )

    pt_stats = curve_stats(result["test_curve1"], warmup)
    tm_stats = curve_stats(result["test_curve2"], warmup)
    
    return {
        "dataset": dataset,
        "seed": seed,
        "tau": tau,
        "warmup": warmup,
    
        "best_mse_patchtst": result["best_mse1"],
        "best_mse_tsmixer": result["best_mse2"],
        "best_val_patchtst": result["best_val1"],
        "best_val_tsmixer": result["best_val2"],
    
        "post_warmup_best_patchtst": pt_stats["post_warmup_best"],
        "post_warmup_best_tsmixer": tm_stats["post_warmup_best"],
        "last10_mean_patchtst": pt_stats["last10_mean"],
        "last10_mean_tsmixer": tm_stats["last10_mean"],
        "early_spike_patchtst": pt_stats["early_spike"],
        "early_spike_tsmixer": tm_stats["early_spike"],
        "late_drift_patchtst": pt_stats["late_drift"],
        "late_drift_tsmixer": tm_stats["late_drift"],
        "final_mse_patchtst": pt_stats["final_mse"],
        "final_mse_tsmixer": tm_stats["final_mse"],
    }

def curve_stats(test_curve, warmup):
    curve = np.asarray(test_curve, dtype=float)
    n = len(curve)

    early_end = min(10, n)
    last_start = max(0, n - 10)
    warmup_start = min(warmup, n - 1)

    post = curve[warmup_start:]
    best = float(np.min(post))
    last10 = float(np.mean(curve[last_start:]))
    early_spike = float(np.max(curve[:early_end]) - curve[0])
    late_drift = float(last10 - best)

    return {
        "post_warmup_best": best,
        "last10_mean": last10,
        "early_spike": early_spike,
        "late_drift": late_drift,
        "final_mse": float(curve[-1]),
    }
    
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="Weather")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--taus", nargs="+", type=float, default=[0.005])
    p.add_argument("--warmups", nargs="+", type=int, default=[5])
    p.add_argument("--out", default="analysis/generated/ts_sensitivity.csv")
    args = p.parse_args()

    rows = []
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for tau in args.taus:
        for warmup in args.warmups:
            for seed in args.seeds:
                rows.append(run_one(args.dataset, seed, tau, warmup, args.epochs))
                pd.DataFrame(rows).to_csv(args.out, index=False)

    print("saved:", args.out)

if __name__ == "__main__":
    main()