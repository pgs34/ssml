# Validation of commit `2a840154acb7` (2026-10-25)

This record predates the move to the repository root.

- All 406 configurations pass schema/protocol checks; every TD teacher reference
  points to a registered Solo run. Configurations contain no original-machine paths.
- All 52 copied source files match their recorded release hashes. Model/trainer
  files and the sealed core function AST hashes match the archived scientific
  engine. Path-only adaptations are listed in `source_provenance.json`.
- 14 CPU unit tests pass. They cover operator ties/zeros and symmetry, separate
  subset reductions and detached reweighting, train-only forecasting scaling,
  matched initialization across methods and independent seeds, baseline modes
  and coefficients, fixed-file Darcy checksum/partition behavior, environment
  data paths and refusal to overwrite existing run directories.
- The numerical summary script reproduces all 18 main summary rows and 12
  main SSML-versus-Solo/DML statistical comparisons from the seed-level exports.
- All three plot generators run without training data or checkpoints. The four
  resulting PNG files match the final local manuscript figures byte for byte;
  the SHA-256 values are recorded in `figure_verification.json`.
- Training launch dry-runs resolve stable job/config/output identifiers correctly.
  Raw datasets, checkpoints, histories, and private correspondence are excluded.

These are package and protocol checks, not a fresh repetition of the full
scientific experiments on a different machine. Full training requires prepared
public datasets and a compatible CUDA environment.
