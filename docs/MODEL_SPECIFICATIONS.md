# Model specifications and source map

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
