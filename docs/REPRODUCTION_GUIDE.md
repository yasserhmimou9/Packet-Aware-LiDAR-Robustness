# Three reproduction levels and command status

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
python scripts/check_release.py --root PATH_TO_CLEAN_DISTRIBUTABLE_COPY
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

Fresh training records a new honest source-tree provenance because packaging metadata differs. Do not restore the historical training_gate.json into that fresh training output directory or edit it to make a mismatch disappear. Later frozen benchmark verification still requires the exact original checkpoint/component hashes; a different retrained model cannot silently replace the frozen model.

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
