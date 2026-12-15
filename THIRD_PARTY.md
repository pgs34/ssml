# Source acknowledgements

`vendor/PatchTST` contains the reference code from
https://github.com/yuqinie98/PatchTST at commit
`204c21efe0b39603ad6e2ca640ef5896646ab1a9`.
Its Apache-2.0 license is retained in `vendor/PatchTST/LICENSE` and per-file hashes
are in `vendor/patchtst_source.json`. This code is used only by the separately
configured `OfficialPatchTST` Solo reference. The main PatchTST implementation is
in `src/models/time_series.py`.

The SwitOKD and SMKD-P adaptations are carried from this project's earlier
`final` branch, commit `5374701ce3147fcb767c9eff746c2a005b17b05f`.
Their implementation headers describe their originating methods and the
classification/regression adaptations. They are evaluated here under the stated
R2 coefficients and reporting protocol.

`vendor/neuralop_pt_dataset.py` preserves the earlier Neural Operator dataset
inspection source. The current fixed-file Darcy entry point does not import it
or the legacy Neural Operator loader. Dataset contents and trained models are
not redistributed in this package.
