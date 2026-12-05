# Frozen calibration transfer and selective reliability

Phase008 fitted one temperature per frozen model/seed and shared score thresholds on
33 calibration takes: clean and independent10%/25% only, corruption domain8080201.
Targets50/70/90% were calibrated using equal-condition/equal-take weights and complete
score-tie inclusion. Test labels were not used in fitting, threshold selection or
confidence inputs. Phase009 tested all frozen settings without refitting. Calibration
fit metrics remain in Phase008 and are not reported as independent final-test metrics.

P1, native C, 50% burst32, final-test MSP:

| Calibration target | Actual coverage | Selective risk |
|---|---:|---:|
| 0.50 | 0.092411 | 0.038398 |
| 0.70 | 0.241295 | 0.059805 |
| 0.90 | 0.579985 | 0.192753 |

Equal means over the15seed pairs; all15 risks are defined for these MSP rows.
Risk is conditional misclassification among accepted windows, not one minus MacroF1.
Coverage includes every eligible window in its denominator. Globally, risk is undefined
if a seed accepts nothing; conditional-defined means and defined-seed counts are retained,
and an unconditional seed mean is not fabricated by silently dropping undefined risks.

Final-test NLL: raw 1.201077, temperature 1.084252.
ECE after temperature 0.176984, using15 equal-width bins; Brier is
the sum of squared errors over classes. Complete rows in tables/T5* and supplement.
Temperature is frozen from Phase008, not re-optimized on severe losses.

MSP, top-two margin, negative entropy and temperature MSP are compared. Retrospective
risk-coverage curves rank observed test confidence after evaluation; they do not replace
operational frozen thresholds. AURC includes whole score-tie groups with right-step
integration, no oracle label ordering. Partial AURC is unnormalized on the shared
attainable coverage domain. All whole windows are nonempty here, so this domain is
[0,1] and partial/full AURC coincide empirically. Partial observation loss still occurs.
Empty-window uniform fallback/abstention has synthetic/software validation only.
No distribution-free, conformal, selective deployment-risk or safety guarantee follows.
