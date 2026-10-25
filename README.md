# Selective-Supervised Mutual Learning (SSML)

The **current second-revision experiments** are in [`revision2/`](revision2/README.md).
Use that directory for the updated code, fixed data partitions, matched-seed
results, statistical comparisons, and final figure reproduction.

- [Installation, data preparation and training](revision2/README.md)
- [406 experiment configurations](revision2/jobs.json)
- [Current numerical results](revision2/final_results/README.md)
- [Reproduce four final figures](revision2/reproduce/README.md)

Quick checks from the repository root:

```bash
python revision2/run.py check
python revision2/run.py test
python revision2/analysis/summarize.py --output-dir /tmp/ssml-r2-tables
```

Datasets, training checkpoints and raw run histories are not uploaded. Prepare
public datasets separately as documented in `revision2/README.md`. Full training
requires CUDA; protocol tests and reproduction from the included numerical
exports can run on CPU.

The root `src/`, `experiments/`, `analysis/`, `results/`, manuscript and PNGs are
retained from the earlier release for historical continuity. Their results do
not describe the updated R2 protocol. Running an old root script will use that
old implementation, so use the `revision2/` entry points for current work.
