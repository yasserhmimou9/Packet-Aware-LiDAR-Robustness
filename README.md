# Packet-Aware-LiDAR-Robustness

**Random point deletion can overestimate robustness to burst packet loss in LiDAR-based human activity recognition**

Scientific software package, version **v1.0.0**. Target journal: Scientific Reports
(Nature Portfolio). The manuscript is not described as accepted or published. The software is publicly accessible at https://github.com/yasserhmimou9/Packet-Aware-LiDAR-Robustness.

Random point deletion may not reproduce the structured geometry, scan membership and
availability effects of removing LiDAR packets. This project contributes a controlled
measurement framework and a frozen HAR robustness evaluation, not a superior architecture.

| Arm | Controlled mechanism |
|---|---|
| A | Random point deletion with retained-point budget matched to B; clean membership/exports. |
| B | Packet-owned point deletion within fixed clean scan membership; same mask as C. |
| C | Native replay after MSOP deletion; DIFOP intact; recomputed scans/callbacks/exports. |

Prespecified P1,50%burst32,2s causal windows:Macro-F1 A=0.993970838,B=0.382387534,
C=0.671301717; A-C=0.322669121,15/15positive seed pairs. **C-B=+0.288914182** is retained.
B/C does not isolate a purely temporal cause, and A/C downstream point counts differ.
The matrix comprises32testtakes,960masks,2912takeconditions,25instances/ninefamilies,
72800evaluations. See [results verification](docs/RESULTS_VERIFICATION.md).

## Install and quick start

Python3.12,Node20+ for optional reference integration, and `uv` are required. From this
directory (PowerShell or a compatible shell):

```sh
uv sync --frozen --extra dev
uv run --frozen python -m release_tools.smoke
uv run --frozen python -m release_tools.verify_results
uv run --frozen python -m release_tools.figures --output generated/manuscript
uv run --frozen pytest -q
```

Levels1/2 need no recordings, checkpoints, retraining or CUDA hardware. The historically
pinned Torch CUDA wheel can execute these CPU checks; hide GPUs with CUDA_VISIBLE_DEVICES=-1.
Installation is not automatically lightweight in download size. Optional reference tests
are explicitly skipped without the externally obtained pinned decoder; see [setup](docs/DATASET_SETUP.md).
The tested isolated validation and exact installed versions are documented in docs/VALIDATION.md
and manifests/ENVIRONMENT.json. The GitHub Actions CPU validation completed successfully (235 passed, 6 skipped).

## Reproduction and contents

`src/lidar_debias/` preserves validated algorithms; `src/release_tools/` supplies only
packaging/aggregate adapters. `scripts/` contains historical launchers plus an external
dependency installer and an explicit Level3 reproduction plan. `configs/` preserves
actual settings; `tests/` contains synthetic tests; `examples/` explains the synthetic
fixture; `results/` contains aggregate evidence; `figures/` holds the approved main figures;
`manifests/` traces sources, hashes, dependency provenance and release exclusions.

- [Installation](docs/INSTALLATION.md) and [dataset access](docs/DATASET_SETUP.md)
- [Experimental protocol](docs/EXPERIMENTAL_PROTOCOL.md) and [model specifications](docs/MODEL_SPECIFICATIONS.md)
- [Three reproduction levels and unexecuted Level3 steps](docs/REPRODUCTION_GUIDE.md)
- [Numerical correction and initial test exposure](docs/NUMERICAL_CORRECTION.md)

Original dataset:[WorkLiDAR-201](https://zenodo.org/records/24318284),
DOI10.5281/zenodo.24318284. Obtain it independently under its access terms; no automatic
dataset download is provided. Exact participant-linked partition and gate resources,
raw recordings and checkpoints are not bundled. Hashes and unavailable-resource contracts
are documented; Level3 is conditional and was not executed in Phase011.

## Computational scope and limitations

Measured historical R1 take-wall sum5936.024s excludes startup/model loading; GPU allocated
peak2.609GB/reserved3.456GB, prediction storage153.596MB. These are measured local run
figures, not whole-project cost, CPU peak or real-time deployment claims. See resource JSON.
Level3 uses the frozen BF16/CUDA batch32 contract; CPU smoke is not its numerical replacement.

**One annotated participant; one acquisition environment; simulated packet losses;
context-conditional evaluation; no demonstrated architectural superiority; no
participant-independent generalisation; no distribution-free risk guarantee.** Nominal
blocks are not verified independent sessions. Lying is not fall detection. Keep the
negative development results, C>B finding, calibration-transfer failure and R1 restart.

## Citation, licensing and controlled access

The supplied CITATION.cff records the provided authors/ORCIDs and proposed v1.0.0.
Original first-party software is licensed under MIT (LICENSE). Approved original
aggregate results and first-party scientific figures, including results/ and figures/,
are licensed under CC BY4.0 (LICENSES/CC-BY-4.0.txt and results/LICENSE).
See LICENCE_SCOPE.md; these grants do not cover third-party code, recordings,
restricted derivatives, trained checkpoints or withheld historical metadata/manifests.
Rightsholder approval is CONFIRMED_BY_PROJECT_LEADER. The public repository is https://github.com/yasserhmimou9/Packet-Aware-LiDAR-Robustness. No article acceptance or DOI is claimed.

Three levels remain distinct:Level1 synthetic CPU,Level2 archived aggregate verification,
Level3 full experimental reproduction requiring restricted exact resources and separate
authorization. The public software package alone cannot reproduce the full original benchmark.
CONTROLLED_ACCESS.md lists resource-specific restrictions and a request procedure.
