"""Does this cluster reproduce the stored CIFAR curves? (environment check)"""
import argparse, ast
import numpy as np, pandas as pd
from experiments.cifar_common import run_image_ssml_experiment, initial_image_model_states

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="cifar10")
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

st = initial_image_model_states(a.dataset)
r = run_image_ssml_experiment(a.dataset, a.seed, "CNN", "MLP", epochs=a.epochs, initial_states=st)

stored = pd.read_csv(f"results/{a.dataset}/experiment_results_cnn_mlp.csv")
ref = np.asarray(ast.literal_eval(stored["test_curve1"].iloc[a.seed]), float) * 100
mine = np.asarray(r["test_curve1"], float) * 100
n = min(len(ref), len(mine))
print(f"\n=== {a.dataset} CNN, SSML, seed {a.seed}: 이 기기 vs 저장된 곡선 ===")
print(f"{'epoch':>7} {'여기':>9} {'저장':>9} {'차이':>8}")
for e in [0, 5, 20, 50, 100, 150, n - 1]:
    if e < n:
        print(f"{e:>7} {mine[e]:9.3f} {ref[e]:9.3f} {mine[e]-ref[e]:+8.3f}")
d = mine[:n] - ref[:n]
print(f"\n마지막 50에폭 평균차 : {d[-50:].mean():+.3f} pt")
print(f"전체 평균 절대차     : {np.abs(d).mean():.3f} pt")
