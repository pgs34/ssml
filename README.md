# SSML Reproducibility Notes

This package contains the organized SSML experiment code and the canonical result
CSVs used to reproduce the submitted paper tables and figures.

## Reproduce paper tables and plots

From this directory, run:

```bash
python analysis/reproduce_paper_results.py
```

Alternatively, open and run:

```text
analysis/reproduce_paper_results.ipynb
```

The script writes:

- `analysis/generated/paper_table_summary.csv`
- `learning_curves_burgers1d.png`
- `learning_curves_darcy2d.png`
- `learning_curves_cifar10.png`
- `learning_curves_cifar100.png`
- `learning_curves_ETTh1.png`
- `learning_curves_Weather.png`
- `bar_comparison_ETTh1.png`
- `bar_comparison_Weather.png`

For time-series results, the paper uses `warmup=5`: after the first five epochs,
the validation-best epoch is selected and the corresponding test MSE is reported.
The analysis script applies that rule directly from the stored validation and
test curves.

## Canonical pair order

The result files and analysis use the same branch order as the paper:

- Operator learning: `FNO+DeepONet`
- Image classification: `CNN+MLP`
- Time-series forecasting: `PatchTST+TSMixer`

For compatibility with earlier cleaned runs, the analysis script can also read
legacy reversed filenames, but the canonical saved names follow the paper order.

## Rerun experiments

To check whether the corrected operator SSML loss changes the paper's most
important operator row, rerun only the FNO+DeepONet SSML pair first:

```bash
python experiments/operator_fno_deeponet_rerun.py --dataset burgers --epochs 1000
python experiments/operator_fno_deeponet_rerun.py --dataset darcy --epochs 1000
```

Burgers uses `data/burgers_data_R10.mat`; if the file is missing, the loader
attempts to download it automatically. Darcy additionally needs the `neuralop`
module because `src/datasets/darcy.py` uses `DarcyDataset` from the Neural
Operator package.

Dataset download behavior:

- Burgers: downloads `burgers_data_R10.mat` to `./data/` when missing.
- Darcy: uses `neuralop.data.datasets.DarcyDataset(..., download=True)`.
- CIFAR-10/100: uses torchvision with `download=True`.
- ETTh1/Weather: uses the time-series loader with `auto_download=True`.

The rerun files are written separately, without overwriting the paper CSVs:

```text
results/operator_rerun_fixed/burgers1d/experiment_results_fno_deeponet.csv
results/operator_rerun_fixed/darcy2d/experiment_results_fno_deeponet.csv
```

After rerunning, compare the fixed-loss results with the paper CSVs:

```bash
python analysis/compare_operator_rerun.py --dataset burgers1d
python analysis/compare_operator_rerun.py --dataset darcy2d
```

For a quick smoke test before the full run, use a small epoch count:

```bash
python experiments/operator_fno_deeponet_rerun.py --dataset burgers --epochs 2 --seeds 0
```

Full suites can still be run with:

```bash
python experiments/burgers.py
python experiments/darcy.py
python experiments/cifar10.py
python experiments/cifar100.py
python experiments/ts_etth1.py
python experiments/ts_weather.py
```

The operator SSML trainer now builds the actual training losses only after the
SSML masks are computed, so comparison logic and gradient-bearing loss terms are
kept separate.
