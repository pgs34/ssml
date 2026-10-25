# SSML: second-revision reproducibility package

This directory is the entry point for the updated six-benchmark experiments.
It contains one portable training engine, **406 current-protocol configurations**,
seed-level numerical exports, CPU protocol tests, and the code/data needed to
regenerate four final figures. The parent directory retains the earlier release;
its old results and scripts are not the current R2 results.

## Contents

| Path | Purpose |
|---|---|
| `run.py` | List, check, launch and explicitly resume an experiment |
| `src/`, `experiments/revision_job.py` | Models, routing, losses, data adapters, training and checkpoint selection |
| `configs/`, `jobs.json` | All 406 configurations and stable run identifiers |
| `reference/data_protocol.json` | Fixed Darcy file hashes and selected indices |
| `tests/` | Synthetic-data tests of routing, losses, initialization, baselines and portable paths |
| `final_results/` | Frozen seed-level and aggregate numerical evidence |
| `analysis/summarize.py` | Recompute the six main first-branch summaries and paired statistics |
| `reproduce/` | Generate the four PNG figures from frozen curve data |
| `vendor/` | PatchTST reference code, license and pinned source metadata |
| `source_provenance.json` | Original-engine hashes and the small publication-specific adaptations |

Raw datasets, model checkpoints, training histories, private manuscript and review
correspondence are not included. No new scientific training was performed to
prepare this package; the exports come from the completed experiments.

## Environment

Use Python 3.11 or later (the recorded environment used Python 3.12.4).
The recorded training environment used PyTorch 2.4.1,
torchvision 0.19.1, NumPy 1.26.4, SciPy 1.15.2, pandas 2.2.3 and
scikit-learn 1.5.1. Install the PyTorch/torchvision build appropriate for your CUDA
runtime, then install the other requirements:

```bash
python -m pip install -r revision2/requirements.txt
python revision2/run.py check
python revision2/run.py test
```

Full training requires a CUDA GPU. The CPU protocol tests and numerical/figure
reproduction do not require a GPU or datasets. `reproduce/requirements-observed.txt`
also records the plotting environment; exact PNG bytes can depend on package/font
versions. The fixed Darcy training path reads the stored tensors directly and does
not require installing `neuraloperator`. Its old loader in `src/datasets/darcy.py`
is retained for source provenance, not used by the released experiment entry point.

## Prepare datasets separately

Training never downloads or changes the datasets. Set an absolute data directory:

```bash
export SSML_R2_DATA_ROOT=/absolute/path/to/ssml-data
```

Without this variable, the default is the repository's `data/` directory. Required layout:

```text
ssml-data/
  burgers_data_R10.mat
  darcy/darcy_train_64.pt
  darcy/darcy_test_64.pt
  cifar-10-batches-py/...
  cifar100/cifar-100-python/...
  ETT-small/ETTh1.csv
  weather/weather.csv
```

Sources are the [FNO data collection](https://github.com/neuraloperator/physics_informed),
[Neural Operator Darcy dataset](https://github.com/neuraloperator/neuraloperator),
[CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html),
[ETDataset](https://github.com/zhouhaoyi/ETDataset), and the
[Time-Series-Library data collection](https://github.com/thuml/Time-Series-Library).
Obtain the original files rather than changing formats to satisfy the loaders.
The Darcy loader checks the SHA-256 hashes in `reference/data_protocol.json`;
files with different contents are rejected. Burgers reads the `a` and `u` arrays
and subsamples the spatial axis by eight, as in the recorded experiments.

## Launch or resume a run

Commands below are issued from the repository root; the launcher itself works
independently of the current working directory.

```bash
python revision2/run.py list --dataset burgers --method ssml
python revision2/run.py launch --job main_burgers_ssml_FNO_DON_s0 --dry-run
CUDA_VISIBLE_DEVICES=0 python revision2/run.py launch --job main_burgers_ssml_FNO_DON_s0
```

The stable run identifier in `jobs.json` determines the directory under
`revision2/runs/`. Existing directories are never reused implicitly. The launcher
records the config, environment, source hashes/snapshot, log, history and
checkpoints. A stopped run with `checkpoints/last.pt` can be resumed explicitly:

```bash
CUDA_VISIBLE_DEVICES=0 python revision2/run.py launch --job main_burgers_ssml_FNO_DON_s0 --resume
```

For an intentionally changed configuration, copy/edit its JSON and use
`--config /absolute/path/to/config.json --run-id a-new-name`. A changed config
cannot resume an old checkpoint. `--stop-after-epoch` is available for checking
resume behavior; it does not reduce the configured scientific epoch budget.

TD-KD needs the matching Solo teachers to finish first. Teacher paths are
relative to `revision2/`, use the stable run identifiers, and are listed in each
TD config. For example, run `main_burgers_solo_FNO_s0` and
`main_burgers_solo_DON_s0` before `main_burgers_td_FNO_DON_s0`. Check `jobs.json`
and each config for homogeneous replica-1 dependencies. A custom Solo `--run-id`
requires updating the corresponding TD config. Checkpoints are intentionally
not distributed. Select runs explicitly; no multi-GPU campaign is started by
these examples.

## Reporting protocol

- Seeds 0–4 use independently initialized models; within a seed, the same
  architecture/replica initialization is matched across training methods.
  Homogeneous peers use separate replica indices 0 and 1.
- Burgers uses the first 1,000 samples for training and the next 100 for testing.
  Darcy uses indices 0–799 of the supplied training file and 0–199 of the separate
  test file, without normalization. The superseded 35 seed-dependent Darcy runs
  are excluded from this release.
- CIFAR uses the fixed 5,000-image training subset with subset seed 42 and the
  official test set. Operator and classification results use the final epoch
  (1,000 and 2,000 respectively), with both branches evaluated together.
- Main forecasting uses look-back 336, horizon 96, train-only scaling,
  chronological 60/20/20 splits and 100 epochs. All methods use five fully
  supervised warm-up epochs. A pair's checkpoint minimizes its mean validation
  MSE **strictly after warm-up**; Solo uses its own validation MSE. Test scores
  do not select checkpoints. Pair means average metrics, not predictions.
- The sensitivity study uses two seeds and 50 epochs; it is descriptive. Its
  checkpoint is also selected after the configured warm-up. The separate
  official-code PatchTST Solo reference changes multiple factors, including
  dataset partitions and the optimization/model recipe; do not combine it with
  the controlled main-method comparison. SSML on official PatchTST is untested.
- SSML uses separate means over active supervised and imitation subsets. An
  empty subset contributes zero. Imitation coefficients are 1 for operator
  learning/classification and 0.5 for forecasting; DML uses 0.5. Classification
  SSML uses temperature 2 KL with the temperature-squared multiplier.
  Forecast routing compares channel-mean absolute errors, while losses use MSE.
  See `src/trainers/revision.py` for the exact task-specific masks and tie cases.
- Paired tests are primary, with Welch tests as sensitivity analyses. All tests
  are two-sided and unadjusted for multiple comparisons; sample SD uses N−1.

The configurations comprise 200 main, 60 forecasting appendix, 60 operator
appendix, 20 classification appendix, 20 additional Solo, 36 sensitivity and
10 official-reference runs. Different roles/protocols must remain separate.

## Reproduce numerical summaries and figures

```bash
python revision2/analysis/summarize.py --output-dir /tmp/ssml-r2-tables
python revision2/reproduce/plot_operator_timeseries.py --output-dir /tmp/ssml-r2-figures
python revision2/reproduce/plot_classification.py --output-dir /tmp/ssml-r2-figures
python revision2/reproduce/plot_sensitivity.py --output-dir /tmp/ssml-r2-figures
```

Outputs must not already exist. The plots use five-seed mean/sample-SD curves
and the two-seed sensitivity summaries supplied in `final_results/`; they do not
read unavailable training histories or edit manuscript text. Consult
[`final_results/README.md`](final_results/README.md) for units and source roles.

## Provenance and scope

The public engine comes from `revision_r2_darcy_fixed`, which contains the fixed
Darcy loader plus the additional baseline implementation. Core model/trainer
files, initialization, evaluation, training-epoch logic and checkpoint-writing
functions retain their archived hashes. Publication adaptations resolve dataset
and teacher paths portably and replace the machine-specific launcher. They are
recorded in `source_provenance.json`; original development workspaces and raw
run archives remain separate. Moving the package is tested, but full training
has not been repeated on another computer.

The scalar operator imitation contribution is a positive reweighting of the
supervised gradient at that unit. Its local comparison does not guarantee the
full minibatch/Adam trajectory or cover classification KL and multivariate
forecasting. The masked-supervised control does not statistically resolve an
additional peer-target benefit over routing/reduction with five seeds; this is
not an equivalence result. Numerical improvements should be interpreted together
with the reported uncertainty and statistical comparisons.
