# Frozen scientific protocol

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
