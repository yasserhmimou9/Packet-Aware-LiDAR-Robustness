# ruff: noqa: E501 -- exact commands and scientific documentation.
"""Document release-only packaging and the limits of reproduction, without running it."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "release/Packet-Aware-LiDAR-Robustness"


def doc(name, body):
    path = CODE / "docs" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body.strip() + "\n", encoding="utf-8")


def main():
    doc(
        "INSTALLATION.md",
        """# Installation

Use Python3.12 and the pinned dependency specification in pyproject.toml/uv.lock.
Proposed distribution version1.0.0 changes packaging metadata only; the legacy
`lidar_debias` module name and its historical0.0.1 version constant remain unchanged.
`release_tools` is new packaging-only code. No externally pretrained weights are used.

```sh
uv sync --frozen --extra dev
uv run --frozen python -c "import lidar_debias, release_tools; print('imports OK')"
uv run --frozen python -m release_tools.smoke
uv run --frozen python -m release_tools.verify_results
```

The measured validation used uv0.11.7 and Python3.12.10 in a separate private workspace,
not the original project environment. Full installed package versions and wheel hashes
are in manifests/ENVIRONMENT.json and uv.lock. Core pins:NumPy2.3.3,pandas2.3.3,
SciPy1.16.2,scikit-learn1.7.2,PyTorch2.5.1+cu121,Matplotlib3.10.7,PyYAML6.0.3;
dev pytest8.4.2,Ruff0.15.10,setuptools82.0.1. Optional geometry:Open3D0.20.0.
The isolated validation includes the geometry extra to exercise the existing test suite:
`uv sync --frozen --extra dev --extra geometry`. CPU execution does not remove the
CUDA-wheel download dependency. Windows validation is measured; Linux CI is prepared,
not executed remotely. No new public package, repository or release date is assigned.

Node20+ is needed only for external reference tests or full replay; the observed Node
version is recorded in the environment manifest. There are no reference npm dependencies.
Never put an environment, cache, raw dataset or decoder inside a distributable ZIP.
""",
    )
    doc(
        "DATASET_SETUP.md",
        """# Dataset and external decoder setup

Original data:https://zenodo.org/records/24318284; DOI10.5281/zenodo.24318284.
That DOI is not a software/results DOI for this project. Dataset download is manual
and separate; no recordings are automatically fetched. Historical metadata declared
CC-BY-4.0, but current Zenodo/API checks were inaccessible during Phase011. Treat this
as a documented verification limit and inspect the actual access/consent terms for any
future use. Internal research and publication-of-findings author permission is already
confirmed; do not reopen general author authorization.

Reference:https://github.com/Soufnex/WorkLiDAR201, revision
4a098f4474320f103f14cdc08a13ac69ea20862f. This revision contains the archive
`WorkLiDAR-201 Collection.zip`; decoder is inside its `src/decoder.js`, not a root src tree.
Obtain that archive separately if permitted and verify SHA256
0996136bffc56703d5f881441d7039e38357ab8775cbb518190838a497a8c20c.
Extract the decoder in a private directory. It must have SHA256
3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f.
Do not execute the acquisition CLI, install arbitrary npm packages or copy the reference
archive into this candidate. The root Apache2.0/embedded unselected-licence discrepancy
is recorded in THIRD_PARTY_NOTICES.md; no blanket redistribution decision is inferred.

On a separate private copy of the software candidate (never the distributable tree):

```sh
python scripts/install_reference.py --decoder PATH_TO_LOCALLY_OBTAINED_DECODER --workspace PRIVATE_WORKSPACE
```

The installer validates the exact source bytes, refuses a different existing file and
installs only the decoder under the historical private output path. Node bridges load
only that source, retain DIFOP and disable acquisition/network modules. Existing
reference tests then operate on synthetic PCAP packets, not recordings. Without the
decoder, affected tests are explicitly skipped, not claimed as passed.

Level3 needs the separately approved original take-to-role manifest and historical
input/gate bundle. `results/manifests/PARTITION_MANIFEST.json` is only aggregate role
counts and a SHA commitment; it cannot replace exact assignments. Input layout is
`data/raw/WorkLiDAR-201/<original-take>/raw.pcap`, calibration.json,session.json and
original annotation/PCD resources as required by historical audits. No raw metadata,
recording identities or credentials are provided. Purged observations remain sealed.
""",
    )
    doc(
        "EXPERIMENTAL_PROTOCOL.md",
        """# Frozen scientific protocol

Use the actual configs/phase003a..010 files and results/frozen/FINAL_BENCHMARK_PROTOCOL.md,
PRIMARY_ENDPOINT_AMENDMENT.md and FROZEN_INFERENCE_SPEC.json. Historical phase limits in
those records identify when choices were frozen; they are not new release permissions.

201 original takes:72train,31validation,33calibration,32test,33purged. Role/class counts
and nominal-block counts are included. Same-take frames/variants stay together. One-take
embargo and within-run ten-take blocks do not certify independent sessions; test has
one nominal block per class. Exact assignment is withheld with its original SHA256.

Training/validation used clean and independent10%/25%, seven unique conditions, H2s,
stride1s,prefix3s,1,024points,max32slots, training-only normalization. Models were trained
from scratch on WorkLiDAR-201 only, with no external training examples or weights.
Configs preserve AdamW/LR/epoch/patience/seed/distribution/weighting and architecture
choices. Frozen model manifest gives selected checkpoint paths/hashes, not weights.

Calibration:33 separate takes; clean/independent10%/25% only; domain8080201. One scalar
temperature per model/seed, frozen confidence thresholds for targets50/70/90%; complete
score ties retained. Temperature, MSP, margin, entropy are not new methods here.

Final test:clean once plus A/B/C × independent/burst32 ×10/25/50% ×5domains8090101..8090105.
Sampling domain6060301 and model domains6061001..6061003, with prior seed0. Stable
take-dependent hashing and point RNG are preserved in source/frozen inference spec.
32takes,960masks,2912takeconditions,25instances/ninefamilies,72800evaluations.

Each take contributes total confusion mass1 via inverse anchor weights; compute
four-class MacroF1 from pooled weighted confusion, then average seeds. The primary is
P1,A-C,burst32,target50%,H2s, equal mean of15 paired differences. Never average per-take
F1 or pool seeds before the nonlinear metric. BF16 eval/batch32 and R1 float64 output
preserve the frozen contract; RF float64 log probabilities must not be rounded to float32.

A/B match retained-point budgets; B/C share masks. Retained XYZI stay unchanged. C
recomputes scans, callbacks,195ms exports and causal point admission. Host receipts
are timing proxies, not verified laser firing times. Burst32 blocks can coalesce and
the tail block can be shorter; target rates are not substituted for realized loss.

Unavailable windows use log(0.25), deterministic forced class0, and selective abstention.
All whole test windows were nonempty; partial loss occurs. AURC is tie-aware right-step;
shared-domain partial AURC is unnormalized. No statistical population inference, equivalence,
hardware-fault generalization or selective deployment guarantee is supported.
""",
    )
    doc(
        "REPRODUCTION_GUIDE.md",
        """# Three reproduction levels and command status

## Level1 - synthetic CPU

```sh
python -m release_tools.smoke
python -m pytest -q
```

No original recordings or weights. The smoke invokes preserved packet/matched-deletion,
replay-segmentation, causal-window and abstention algorithms on explicitly fabricated
fixtures. Synthetic initialized networks/gradients in tests are software fixtures,
not new recognition training. Optional external reference tests use only synthetic
packets. See VALIDATION.md for actually executed status and explicit skips.

## Level2 - manuscript aggregates

```sh
python -m release_tools.verify_results --results results --output generated/verification
python -m release_tools.figures --results results --output generated/manuscript
python scripts/check_release.py --root .
```

Independently rebuild all15 primary pairs from archived weighted confusion, verify A/B,
B/C and count gates at absolute tolerance2e-12, then reproduce main tables and seven
figures through the preserved Phase010 functions. Packaging adapter changes only input/
output routing. The manuscript source is not opened or altered. No models are loaded.
Generated PDF metadata can differ; compare rendered numerical plots/PNG pixels rather
than expecting creation timestamps to match. SHA manifests verify the distributed originals.

## Level3 - full experiment, documented but NOT executed in Phase011

This package provides the actual implementation; it does not pretend the withheld private
metadata/gates/checkpoints are available publicly or replace them with invented values.
Data access, a trusted/private input bundle and suitable GPU environment are prerequisites.
Use a fresh private workspace, never this distributable tree or the historical project.
Inspect the plan first:

```sh
python scripts/reproduce.py --plan
```

The restricted bundle must reconstruct the original relative layout: exact partition/
scope/pilot manifest; trusted training gates and input manifests; stage-specific caches;
normalizer; selected checkpoints or fresh explicitly authorized reproduction outputs;
Phase008 component lock; original R1 execution manifest; and historical source/hash inputs.
Hashes are in results/frozen manifests and manifests/SOURCE_HISTORY.csv. Empty templates,
new random partitions or rewritten false `pre_access_checks_passed` gates are forbidden.
Approval documents are not fabricated. Preparation scripts that relied on private leader
attachments are excluded; restoration and verification of their frozen outputs is explicit.

Future reproduction commands, only after separate scientific authorization and private
workspace preparation:

```sh
python scripts/reproduce.py --workspace PRIVATE_WORKSPACE --stage cache_development --execute
python scripts/reproduce.py --workspace PRIVATE_WORKSPACE --stage train_baselines --execute
python scripts/reproduce.py --workspace PRIVATE_WORKSPACE --stage backbone_extract --execute
python scripts/reproduce.py --workspace PRIVATE_WORKSPACE --stage architecture_selection --execute
python scripts/reproduce.py --workspace PRIVATE_WORKSPACE --stage calibration_cache --execute
python scripts/reproduce.py --workspace PRIVATE_WORKSPACE --stage calibration --execute
python scripts/reproduce.py --workspace PRIVATE_WORKSPACE --stage final_benchmark --execute
```

The private workspace must contain an explicit PRIVATE_REPRODUCTION_WORKSPACE marker;
the launcher checks frozen assignment/normalizer hashes and prerequisites before running.
It runs actual historical launchers, without altering metrics/seeds/model selection.
Stage-specific additional resources are required by those launchers and are not bypassed.
Training baselines uses the original selected seven-condition protocol. Architecture
selection retains P0..P5/strongGRUD and negative comparators; StageB was not triggered
historically and must not be forced. Calibration and final locks preserve their roles.

Packet reconstruction is the actual NativeReplay/ReferenceBackend integration inside
cache/final launchers, not a replacement toy decoder. Historical clean validation had
760/766 exact exported PCD matches,6unmatched,713exact timestamp matches and substantial
duplicate-frame ambiguity. Those limitations are preserved, not called full PCAP-to-PCD
recovery. Phase009 separately had56direct checks/413941381point comparisons against the
pinned decoder. Neither certifies physical channel or firing-time identity.

Dataset preparation here means authorized manual extraction with byte preservation,
then metadata/partition verification using the preserved protocol validators and guards.
The historical full201take raw audit is retained as source, not rerun and not an
authorization to open purged observations. Only role-approved raw resources may be
available to the relevant guard. Refer to the exact source mapping for historical versus
active implementations. All Level3 execution, raw-data equivalence, GPU BF16 replication,
training, calibration and test regeneration are UNEXECUTED in Phase011. Readiness concerns
scientific software release review, not a claim of a fully public raw-to-results rerun.
""",
    )
    doc(
        "MODEL_SPECIFICATIONS.md",
        """# Model specifications and source map

| Frozen family | Validated source | Role |
|---|---|---|
| P0 | architecture_revision/backbone.py,models.py | Same frozen1024D PointNet backbone, masked mean, common512/256/4 head. |
| P1 | same | Feature attention,64unit tanh scorer; prespecified primary. |
| P5 | same | Spatial8+temporal6 scorer, residual/time/age terms; no superiority established. |
| strong_GRUD | same + experiment.py | Shared strong backbone,1024D input decay,128D recurrent state; clinical GRU-D adaptation, not exact reproduction. |
| Original adapted PointNet | training/models.py | XYZI,learned transforms,masked temporal mean,from-scratch training. |
| Compact GRU-D | training/models.py | Compact encoder,missingness,receipt intervals and learned decay. |
| Trust V1 | training/models.py |175815parameters,compact GRU/quality/time/decay/age; negative findings retained. |
| Random Forest | scripts/run_phase_006.py |59geometric/temporal statistics,200trees,selected minimum leaf size. |
| Prior | same | Frozen balanced prior,deterministic tie,low MacroF1=.1 is not useful robustness. |

Development comparators pool,GRU,quality and P2/P3/P4 remain in original source/configs;
architecture search was development-only. P4/P5 matched descriptors do not prove physical
quality. Exact architecture/LR/seed/selection records and checkpoint hashes are in configs,
results/frozen/FROZEN_MODEL_MANIFEST.json and SOURCE_HISTORY.csv. No weights are included.

Active final inference is final_benchmark/inference_r1.py. inference.py and
historical/phase009_initial_runner.py are the excluded R0 history, not default evaluators.
Current cache_phase_008.py differs from the executed edition only by import placement;
historical/phase008_cache_executed.py preserves the original archived bytes. Do not relabel
that edition or the original acquisition refactor as a different scientific algorithm.
""",
    )
    doc(
        "RESULTS_VERIFICATION.md",
        """# Aggregate verification

Use `python -m release_tools.verify_results`. The verifier reads only results/ and its
SHA256SUMS, reconstructs the fixed4class matrices for P1,burst,.5 and each3x5seed pair,
checks total take mass32, computes F1 by2TP/(row+column), and verifies archived A/B/C,
A-C,A-B and C-B pairs at absolute2e-12. Printed nine-decimal manuscript values are for
display; comparisons use full-precision archived CSV floats.

Means:A=.9939708380371256,B=.38238753438877565,C=.6713017167884835;
A-C=.3226691212486423,C-B=.2889141823997076. All15A-C differences positive;
range[.264605572596319,.42855724697946485]. Not independent population replications.
Matrix counts32/960/2912/25/9/72800are checked against archived gates and recognition
table dimensions. A/B budgets and B/C mask identity are checked from audited aggregates;
raw mask provenance is historical evidence, not regenerated in this phase.

Tables and figures use the same approved aggregate values. Point budget ratios
B=.499809,C=.726105 and observations8.844/6.652 undermine a pure temporal reading.
Frozen MSP calibration targets50/70/90%transfer to coverage.092411/.241295/.579985,
risk.038398/.059805/.192753. Frozen temperature NLL1.201077to1.084252 still leaves
ECE.176984. These are final-test transfer findings, not calibration-fit guarantees.
Counter-results and signed negative degradation remain included. No result is optimized.
""",
    )
    correction = (ROOT / "reports/phase_010/NUMERICAL_CORRECTION_AUDIT.md").read_text(
        encoding="utf-8"
    )
    doc(
        "NUMERICAL_CORRECTION.md",
        correction
        + "\n\nThe release retains float64 RF output handling byte-identically in inference_r1.py. "
        "The CPU release test executes that actual RF assignment using a synthetic probability stub and temporarily rerouted device plumbing; "
        "it does not claim CUDA neural/checkpoint reproduction. First-attempt predictions remain private and excluded, not distributed.",
    )
    doc(
        "LIMITATIONS.md",
        (ROOT / "reports/phase_010/LIMITATIONS.md").read_text(encoding="utf-8") + "\n\n"
        "Exact private partitions, participant-level outputs, checkpoints and external reference source are withheld. "
        "Level3 commands are documented, not executed. Synthetic checks do not validate the original human labels or sensor physics. "
        "Root/embedded reference licence discrepancy, unavailable live Zenodo metadata and original-software licence selection remain explicit release-review matters.",
    )
    doc(
        "DATA_GOVERNANCE.md",
        """# Governance and release boundary

CONFIRMED_BY_PROJECT_LEADER covers the already authorized internal research scope and,
in the explicit Phase011 request, publication of scientific findings. Do not ask again
for general author authorization or invent consent documents, ethics IDs or software licences.

This phase authorizes local release-candidate preparation only. It does not authorize
GitHub/Zenodo upload, public redistribution, manuscript editing/submission, new model
training/calibration/test corruptions, purged observation access or Phase012.

Raw PCAP/PCD, original participant metadata, per-record predictions/embeddings/masks,
checkpoints and reference source are excluded. Model checkpoints and exact assignment
are represented by SHA commitments, not participant-level substitutes. Aggregated class
confusion, algorithm-seed results, scalar calibration and8feature normalization statistics
are individually assessed in results/RELEASE_RIGHTS.md. Synthetic test identities and
adversarial paths are labelled fixtures. Author names/ORCIDs/affiliation are explicitly
user-supplied public citation metadata, not leaked participant metadata.

Technical readiness and legal/institutional public-release readiness differ. The latter
still needs original-software/results licence selection and final approved-content review.
No dataset licence is transferred automatically to code, learned artefacts or consent.
Live Zenodo terms were inaccessible; historical CC-BY declaration is not current clearance.
External dependency rights and actual package notices are recorded without vendoring code.
""",
    )
    doc(
        "PACKAGING_MODIFICATIONS.md",
        """# Packaging changes versus scientific implementation

Original project files are unchanged. Release candidates are copies with source/release
SHA256 mappings. Core recognition, decoder integration, corruption, causal construction,
normalization, calibration and weighted metric implementations retain their numerical
algorithms. Only documentary absolute project-root strings are redacted where needed;
these files and checksums are identified in SOURCE_TO_RELEASE_MAPPING.csv. Synthetic
adversarial paths remain fixtures, not real user paths.

The distribution name/version become packet-aware-lidar-robustness1.0.0(proposed); import
name lidar_debias and the legacy version constant are retained. New release_tools imports
preserved Phase010 plotting/table functions and routes only aggregate input/output paths.
No algorithm replacement, RNG change, metric change or unfrozen classifier is introduced.
Two private-attachment/governance-writing administrative scripts are excluded, not rewritten
to manufacture approvals. Actual configurations and prerequisite contracts are retained.

Original source formatting is preserved for exact source hashes; original frozen files
are excluded from automatic formatter rewrites. All original sources undergo Ruff lint
and Python import/test checks. New release adapters/conftest/test files undergo full
Ruff formatting. This distinction is recorded, not a claim that archived source was
reformatted or that source-integrity locks can be silently refreshed. The optional test
collection hook explicitly skips external-decoder tests only when source is missing.

The dependency lock's project root name/version is updated; all other pinned package
versions/sources/dependency edges are verified unchanged. CI is prospective only. External
decoder installation and Level3 executions require a separate private workspace; they
are never implicitly launched by import, smoke, verification or package installation.
""",
    )


if __name__ == "__main__":
    main()
