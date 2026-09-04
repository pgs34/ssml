"""Re-run SSML on CIFAR here, so SSML / SwitOKD / SMKD-P all share one environment.

The manuscript's CIFAR numbers were produced on other hardware; a 200-epoch
reproduction on this cluster drifts by roughly 0.4-1.2 accuracy points, which is
the same size as the SSML-vs-SwitOKD margin.  Re-running only SSML is enough to
put the three methods on equal footing - the paper's own Table 1 keeps its
original values.

Writes one CSV per seed into results/cifar_rerun/<dataset>/.
"""
import argparse, os, time

from experiments.cifar_common import (
    run_image_ssml_experiment, initial_image_model_states, SSML_FIELDNAMES,
)
from src.utils import save_results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["cifar10", "cifar100"])
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    out = args.out_dir or f"results/cifar_rerun/{args.dataset}"
    os.makedirs(out, exist_ok=True)
    states = initial_image_model_states(args.dataset)
    t0 = time.time()
    print(f"[start] {args.dataset} SSML seeds={args.seeds} epochs={args.epochs} "
          f"dev={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)

    for seed in args.seeds:
        res = run_image_ssml_experiment(
            args.dataset, seed, "CNN", "MLP", epochs=args.epochs, initial_states=states
        )
        save_results(os.path.join(out, f"experiment_results_cnn_mlp_seed{seed}.csv"),
                     [res], SSML_FIELDNAMES)
        print(f"  [seed {seed}] done  CNN={res['best1']*100:.3f} MLP={res['best2']*100:.3f}",
              flush=True)

    print(f"[done] {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
