# Development shortcut diagnostics

Current interventions use original PointNet and selected P1 on clean validation only;
all anchors are retained,removed-all clouds become unavailable,empty prior applies.
P1 uses the original backbone and its selected head, without explicit descriptors.
All intervention comparisons use physical batch16 and BF16 within diagnostic runs;
rounding can differ from the batch32 embedding extraction and batch128 head evaluation.
Diagnostics are post-selection and cannot change architecture or hyperparameters.
Post-centering x/y shifts of0.5m test coordinate sensitivity under the assumption
that label stays unchanged; they are not physical translations of the full sensor
acquisition. Translating raw cloud coordinates before own-cloud median centering
cancels algebraically,apart from finite precision; it cannot validate viewpoint invariance.

Persistent0.5m centered voxel proxy fitted on72 clean training takes only,threshold
80% take occurrence: 833 voxels. Background-only,
proxy-removed and random-deletion count-matched controls are applied on clean
validation without labels. Proxy is not verified foreground/human segmentation;
centering means it is not a sensor-relative static-scene map. Results cannot name
furniture or recording locations as causes. Class recalls/confusion are reported.
No clean-reference localization is introduced into native-loss operational inference.

Historical Phase006 diagnostics remain: absolute position0.518623 clean,
acquisition order/date0.590580 clean,point count0.286045,availability0.184748,
spatial0.368811,temporal0.330687 averaged over seven conditions. These supervised
metadata probes are isolated from recognition. They suggest confounding risk,
not that identifiers were recognition inputs or that all contextual shortcuts vanish.

V1 inference-only interventions use all6076 validation cases per seed and identical
frozen checkpoints. Original function is checked exactly before removing terms.
Their scores are not retrained ablations and cannot isolate training-time causation.

## Observed aggregate scores

- v1/original: 0.432479.
- v1/no_decay: 0.419207.
- v1/no_age: 0.431805.
- v1/neither: 0.412769.
- shortcuts/original: 0.755842.
- shortcuts/centered_shift_x_plus_0.5m: 0.581317.
- shortcuts/centered_shift_y_plus_0.5m: 0.540841.
- shortcuts/background_proxy_only: 0.678651.
- shortcuts/background_proxy_removed: 0.180365.
- shortcuts/random_matched_removed: 0.185941.
- selected_P1/original: 0.834218.
- selected_P1/centered_shift_x_plus_0.5m: 0.664181.
- selected_P1/centered_shift_y_plus_0.5m: 0.630335.
- selected_P1/background_proxy_only: 0.799914.
- selected_P1/background_proxy_removed: 0.177397.
- selected_P1/random_matched_removed: 0.186250.

The persistent proxy retains 92.90% of clean observed points;
its removal therefore leaves only 7.10%. The count-matched
random removal is essential: a similarly poor result after both removals is not
evidence that the proxy isolated scene rather than human geometry. Persistent
voxels can include common human locations/poses and shared recording geometry.
Neither furniture dependence nor its absence is established. The centered shift
results show coordinate sensitivity under this intervention, not physical
sensor-translation or cross-environment generalization.
