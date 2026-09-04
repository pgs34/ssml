"""CLI runner for the revision baselines (SwitOKD, SMKD-P).

Writes to result files whose names do not collide with the paper CSVs:
    cifar     -> experiment_results_cnn_mlp_switokd.csv / _smkd_p.csv
    operator  -> experiment_results_fno_deeponet_switokd.csv
    ts        -> patchtst_tsmixer_switokd100.csv
"""
import argparse
import os
import time


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True, choices=["cifar", "operator", "ts"])
    p.add_argument("--dataset", required=True,
                   help="cifar10|cifar100 / burgers|darcy / ETTh1|Weather")
    p.add_argument("--method", required=True, choices=["switokd", "smkd_p", "smkd_s"])
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--result-dir", default=None)
    args = p.parse_args()

    started = time.time()
    print(f"[start] domain={args.domain} dataset={args.dataset} method={args.method} "
          f"epochs={args.epochs} seeds={args.seeds}", flush=True)
    print(f"[env] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    if args.domain == "cifar":
        from experiments.cifar_common import run_switokd_suite, run_smkd_suite
        result_dir = args.result_dir or f"results/{args.dataset}"
        if args.method == "switokd":
            run_switokd_suite(args.dataset, result_dir, epochs=args.epochs, seeds=args.seeds)
        else:
            run_smkd_suite(args.dataset, result_dir, epochs=args.epochs, seeds=args.seeds,
                           b2=-8.0 if args.method == "smkd_p" else 0.0)

    elif args.domain == "operator":
        from experiments.operator_common import run_operator_switokd_suite
        folder = "burgers1d" if args.dataset == "burgers" else "darcy2d"
        result_dir = args.result_dir or f"results/{folder}"
        run_operator_switokd_suite(args.dataset, result_dir, epochs=args.epochs, seeds=args.seeds)

    else:
        from experiments.ts_common import run_ts_switokd_suite
        result_dir = args.result_dir or f"results/ts/{args.dataset}"
        run_ts_switokd_suite(args.dataset, result_dir, epochs=args.epochs, seeds=args.seeds,
                             data_root="data/time_series")

    elapsed = time.time() - started
    print(f"[done] {elapsed/60:.1f} min "
          f"({elapsed/max(args.epochs*len(args.seeds),1):.3f} s/epoch-seed)", flush=True)


if __name__ == "__main__":
    main()
