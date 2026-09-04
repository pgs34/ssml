"""Re-run every time-series regime for the PT+TM pair in ONE process per seed.

The manuscript's stored time-series numbers were produced on different hardware;
PatchTST's attention backward is non-deterministic, so those values are not
comparable with a run made here.  This script rebuilds the whole comparison
locally: for each seed it constructs the loaders and the shared init_pt/init_tm
exactly as run_all_ts_experiments does, then trains Solo, DML, SSML and SwitOKD
from copies of that same initialisation, so every regime is matched.

Output goes to results/ts_rerun/<dataset>/ - the paper CSVs are never touched.
"""
import argparse, copy, os, time

import torch
import torch.nn as nn

from src.datasets.time_series import get_ts_loader
from src.models.time_series import build_ts_model
from src.utils import save_results, set_seed
from experiments.ts_common import (
    _run_single, _run_pair, SINGLE_FIELDNAMES, PAIR_FIELDNAMES, SWITOKD_PAIR_FIELDNAMES,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--data-root", default="data/time_series")
    p.add_argument("--regimes", nargs="+", default=None,
                   help="subset of solo_pt solo_tm dml ssml switokd")
    args = p.parse_args()

    out = args.out_dir or f"results/ts_rerun/{args.dataset}"
    os.makedirs(out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()
    print(f"[start] {args.dataset} seeds={args.seeds} epochs={args.epochs} "
          f"dev={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    for seed in args.seeds:
        set_seed(seed)
        tr, va, te, n_vars = get_ts_loader(
            args.dataset, batch_size=64, seq_len=336, pred_len=96,
            data_root=args.data_root, auto_download=True,
        )
        set_seed(seed)
        init_pt = build_ts_model("PatchTST", n_vars, 336, 96).to(device)
        init_tm = build_ts_model("TSMixer", n_vars, 336, 96).to(device)
        criterion = nn.MSELoss()

        jobs = [
            ("patchtst100", SINGLE_FIELDNAMES,
             lambda: _run_single(copy.deepcopy(init_pt), criterion, tr, va, te,
                                 args.epochs, device, f"{args.dataset}/PT/s{seed}")),
            ("tsmixer100", SINGLE_FIELDNAMES,
             lambda: _run_single(copy.deepcopy(init_tm), criterion, tr, va, te,
                                 args.epochs, device, f"{args.dataset}/TM/s{seed}")),
            ("patchtst_tsmixer_dml100", PAIR_FIELDNAMES,
             lambda: _run_pair("dml", copy.deepcopy(init_pt), copy.deepcopy(init_tm),
                               criterion, tr, va, te, args.epochs, device,
                               f"{args.dataset}/DML/s{seed}")),
            ("patchtst_tsmixer_ssml100", PAIR_FIELDNAMES,
             lambda: _run_pair("ssml", copy.deepcopy(init_pt), copy.deepcopy(init_tm),
                               criterion, tr, va, te, args.epochs, device,
                               f"{args.dataset}/SSML/s{seed}")),
            ("patchtst_tsmixer_switokd100", SWITOKD_PAIR_FIELDNAMES,
             lambda: _run_pair("switokd", copy.deepcopy(init_pt), copy.deepcopy(init_tm),
                               criterion, tr, va, te, args.epochs, device,
                               f"{args.dataset}/SwitOKD/s{seed}")),
        ]
        keys = ["solo_pt", "solo_tm", "dml", "ssml", "switokd"]
        if args.regimes:
            jobs = [j for j, k in zip(jobs, keys) if k in args.regimes]
        for name, fields, fn in jobs:
            res = fn()
            # one CSV per seed; merged afterwards so parallel seeds never collide
            save_results(os.path.join(out, f"{name}_seed{seed}.csv"), [res], fields)
            print(f"  [seed {seed}] {name} done", flush=True)

    print(f"[done] {(time.time()-started)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
