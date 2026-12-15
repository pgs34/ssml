# Frozen current-protocol numerical results

These exports represent 406 current-protocol experiments. The 35 superseded
Darcy runs are excluded. Values are unchanged from the final local exports;
original absolute machine paths in provenance strings have been replaced with
`archive/` prefixes. Such paths identify local archive sources, not files that
are expected to exist in this Git checkout.

- `current/per_run.csv`: named-branch seed-level records, with initialization
  hashes, role, recipe, budget, margin, warm-up and protocol. `raw_metric` is
  classification accuracy as a fraction or the unscaled regression error.
  `metric_scaled` multiplies either by 100; regression tables use 10^-2 units
  and classification tables use percent. Sensitivity `raw_metric` describes
  last-10-epoch performance; `selected_raw_metric` is always the selected
  checkpoint value. Group by role/recipe/protocol before interpreting results.
- `current/main_first_branch.csv`: the six main first-branch comparisons.
- `current/summary.csv`, `comparisons.csv`, `pair_common_checkpoints.csv`:
  aggregate values, two-sided unadjusted tests, and common pair checkpoints.
- `appendix_pairing/`: final-epoch operator/classification pairing results.
- `forecasting_appendix/`: homogeneous/heterogeneous pair common-checkpoint results.
- `darcy_fixed/`: fixed-file Darcy branch/pair/routing exports.
- `sensitivity/`: two-seed 50-epoch selected-checkpoint and last-10 summaries.
- `forecasting_reference/`: the separately configured official PatchTST Solo reference.
- `forecasting_drift/`: selected-checkpoint versus last-10 metrics and warm-up comparisons.
- `figures/`: five-seed mean/sample-SD curves used by the plotting scripts.

The [summary script](../scripts/summarize.py) recomputes the main tables from seed-level values
and checks against these frozen results. Main tests use five matched seeds;
sample SD uses N−1. Paired effect size d_z is signed so positive favors SSML.
Pair means average branch metrics at their common checkpoint, not predictions.
The two-seed sweeps and official-reference recipe are not main comparison rows.
