# Aggregate data dictionary

- `condition`: clean or mechanism/rate/seed/arm code, never a participant or take identifier.
- `model`, `model_seed`, `corruption_seed`: frozen algorithm and RNG domains, not subjects.
- `true_class`, `predicted_class`, `class`:0standing,1walking,2sitting,3lying; not fall events.
- `take_equal_count`:sum of inverse eligible-anchor counts per take in a confusion cell.
  A whole four-class matrix totals32take-equivalent observations. Do not reweight it again.
- `macro_f1`, `balanced_accuracy`, `accuracy`:take-equal pooled-confusion metrics then
  equal seed means where aggregated. `degradation_from_clean` is signed clean minus condition.
- `rate`:target loss fraction; `mean_realized_packet_loss` is measured integer-mask loss.
- `mean_causal_window_point_retention_vs_clean`:mean operational repeated-window ratio,
  not unique physical-return retention. A/C need not have equal downstream information.
- `mean_paired_native_*_reference`:paired C scan/export diagnostics, not actual A/B merges.
  `mean_operational_callbacks/exports_full_capture` distinguish executed schedules.
- `mean_available_observations`:nonempty observations per2s causal window;
  `empty_frequency` describes whole windows, zero in the accepted matrix.
- `coverage`:take-weighted fraction of all eligible windows accepted at a frozen threshold.
- `risk`:conditional error among accepted windows, equal mean of seed risks only when
  all defined; defined-seed counts/conditional-defined means remain explicit. Undefined
  risk is not silently replaced by zero. `calibration_target` is not guaranteed test coverage.
- `nll`, `brier`, `ece`:probabilistic transfer metrics; Brier=sum over4classes, ECE15bins.
- `RISK_COVERAGE_RESULTS`:retrospective plotting grid; exact tie-aware right-step AURC
  retained separately. Shared-domain partial AURC is unnormalized and equals full here.
- `NORMALIZATION_PARAMETERS`:8feature mean/std and effective training counts aggregated
  across clean training data only. No recording-specific features or human coordinates.

Units:receipt/export times and gaps in ms; horizon2000ms; loss rates and risk/coverage
fractions. All15pairs quantify repeated algorithm/mask variation on the same32takes.
One annotated person/room, synthetic deletion and pinned decoder/export limit inference.


Development files retain their phase prefixes:validation-selected metrics are not final-test performance. Calibration_fit metrics were fitted on33mild-loss calibration takes; do not report them as severe-loss test transfer. RECORDING_VARIATION and PAIRED_RECORDING_VARIATION provide pooled accuracy-distribution statistics and paired recording-accuracy contrasts; they are not the primary pooled-confusion MacroF1 contrast or participant-level replication. No recording identifiers are included.
