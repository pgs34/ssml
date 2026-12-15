# Regenerate four final PNG figures

From the repository root, use a new output directory:

```bash
python results/scripts/plot_operator_timeseries.py --output-dir /tmp/ssml-r2-figures
python results/scripts/plot_classification.py --output-dir /tmp/ssml-r2-figures
python results/scripts/plot_sensitivity.py --output-dir /tmp/ssml-r2-figures
```

The scripts read the saved files in `results/data/`. They do not require raw runs,
checkpoints, datasets, or manuscript files. Output names are `curves_operator.png`,
`curves_timeseries.png`, `curves_image.png`, and `sensitivity_forecasting.png`.
Existing outputs are refused. Plotting logic is unchanged from the final local
generators; only the input directory points at the public package.
`requirements-observed.txt` records the original plotting environment.
