#!/usr/bin/env bash
# Exact commands behind the revision-round numbers (Pattern Recognition, PR-D-26-06763).
#
# Run from the repository root, e.g.
#     bash scripts/run_revision_experiments.sh baselines
#
# Every suite uses the reported seed set 0 1 2 3 4.  Epoch budgets are the ones
# used for the submitted tables: 1000 (operator), 2000 (CIFAR), 100 (forecasting).
set -euo pipefail

SEEDS="0 1 2 3 4"

baselines_operator() {
  # Table 3, operator rows.  SwitOKD is reported at imitation weight 0.5 so that
  # it matches the always-on DML coefficient and the forecasting SSML coefficient;
  # the alpha = beta = 1 setting of the original paper is what the code defaults to.
  for ds in burgers darcy; do
    SWITOKD_ALPHA=0.5 SWITOKD_BETA=0.5 \
      python -m experiments.run_new_baselines \
        --domain operator --dataset "$ds" --method switokd \
        --epochs 1000 --seeds $SEEDS \
        --result-dir "results/switokd_a05/$ds"
  done
}

baselines_cifar() {
  # Table 3, classification rows.
  for ds in cifar10 cifar100; do
    SWITOKD_ALPHA=0.5 SWITOKD_BETA=0.5 \
      python -m experiments.run_new_baselines \
        --domain cifar --dataset "$ds" --method switokd \
        --epochs 2000 --seeds $SEEDS \
        --result-dir "results/switokd_a05/$ds"
    python -m experiments.run_new_baselines \
      --domain cifar --dataset "$ds" --method smkd_p \
      --epochs 2000 --seeds $SEEDS \
      --result-dir "results/$ds"
  done
}

baselines_ts() {
  # Table 3, forecasting rows.
  for ds in ETTh1 Weather; do
    SWITOKD_ALPHA=0.5 SWITOKD_BETA=0.5 \
      python -m experiments.run_ts_rerun \
        --dataset "$ds" --seeds $SEEDS --epochs 100 \
        --regimes switokd --out-dir "results/switokd_a05/$ds"
  done
}

sensitivity() {
  # Section 5.4, Figure 5 and Table B.1: one hyperparameter at a time,
  # two seeds per configuration, 50-epoch budget.
  for ds in ETTh1 Weather; do
    lower=$(echo "$ds" | tr '[:upper:]' '[:lower:]')
    python analysis/run_ts_sensitivity.py --dataset "$ds" --epochs 50 --seeds 0 1 \
      --taus 0 0.0025 0.005 0.01 0.02 --warmups 5 \
      --out "results/ts_sensitivity_tau_${lower}_50ep_stats.csv"
    python analysis/run_ts_sensitivity.py --dataset "$ds" --epochs 50 --seeds 0 1 \
      --taus 0.005 --warmups 0 2 5 10 20 \
      --out "results/ts_sensitivity_warmup_${lower}_50ep_stats.csv"
  done
}

significance() {
  # Table 2: paired and Welch t-tests on the stored per-seed values.
  # Writes analysis/generated/statistical_validation.csv.  No GPU, no retraining.
  python analysis/statistical_validation.py
}

case "${1:-all}" in
  baselines)    baselines_operator; baselines_cifar; baselines_ts ;;
  operator)     baselines_operator ;;
  cifar)        baselines_cifar ;;
  ts)           baselines_ts ;;
  sensitivity)  sensitivity ;;
  significance) significance ;;
  all)          baselines_operator; baselines_cifar; baselines_ts; sensitivity; significance ;;
  *) echo "usage: $0 {all|baselines|operator|cifar|ts|sensitivity|significance}" >&2; exit 1 ;;
esac
