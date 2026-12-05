# Mechanistic synthesis

A removes random individual points with B-matched retained-point budgets while keeping
clean scan/export membership. B removes points belonging to deleted MSOP packets within
clean membership/export timing. C removes the same MSOP packet mask and replays the pinned
decoder, retaining DIFOP. A/B equality is before downstream processing and was also
audited for sampled inputs; B/C masks are byte-identical. Retained XYZI values are
unchanged, with packet/block/software channel-index provenance retained. Physical
laser-channel identity and firing times are not independently verified.

At the primary condition, A-B=0.611583304, C-B=0.288914182.
Window point retention/clean is B=0.499809050
and C=0.726104855. These are averages of
operational ratios, with repeated overlapping-window points; not unique physical returns.
Thus A and C do not have identical downstream point budgets.
Available observations/window: B=8.844196,
C=6.651562. Mean maximum export gap:
B=208.250000ms,
C=499.251339ms, using packet-host receipt proxies.

Native scan merging is measured from point-supported clean/native block membership;
it is not inferred from segment-count subtraction. Native callback emission and the
frozen 195ms export policy alter membership and observed scan availability. Causal
clipping excludes point receipts outside the 2s horizon and future context. Sampling,
centering, scan merging and exports can jointly contribute to C outperforming B.
Neither a universal native penalty nor a uniquely temporal causal effect is established.
The pinned decoder and export policy are part of the measured mechanism, not universal
physical sensor behavior. Exact totals and paired-native reference field semantics are
preserved in supplement/TEMPORAL_AVAILABILITY.csv and Phase009 TABLE_SCHEMA_NOTES.md.

Burst32 selects aligned 32-consecutive-MSOP blocks; neighboring deleted blocks can
coalesce and a final block can be shorter. Realized loss/run/time-span measurements
remain in the supplement; target rate is not silently substituted for realized loss.
The Phase009 direct reference checks and independent count audit remain unchanged.
