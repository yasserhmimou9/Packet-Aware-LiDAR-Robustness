# Reviewer-oriented validity audit

| Threat | Verified observation / evidence | Interpretation and permitted scope |
|---|---|---|
| Participant and room | One annotated participant, one room; dataset audit and partition feasibility | Verified limitation; no cross-person, cross-room or population claim. |
| Acquisition order | Date/activity runs are imbalanced; historical supervised order/date probe 0.590580 clean MacroF1 | Plausible confounding; not proof identifiers entered recognition. Metadata probes remain isolated. |
| Absolute position | Historical absolute-position probe 0.518623 clean; centered coordinate interventions reduce P1 validation performance | Evidence of available context and coordinate sensitivity, not proof of a unique spatial shortcut. |
| Persistent scene | P1 background-proxy-only validation 0.799914 vs original 0.834218; proxy retains92.90% of points | Proxy is not verified foreground. Proxy removal and count-matched random deletion both collapse scores; furniture causation is unproven. |
| Nominal block dependence | Fixed chunks within activity runs, one held-out nominal block per class, one-take boundary purge | Purge removes immediate adjacency, not longer dependence; blocks are not certified independent sessions. Strict whole-run four-class splitting infeasible with these data. |
| Clean test near-perfect | P1 clean test0.996279 vs clean validation0.834218 | Confirmed difference, not evidence that test is harder or generalization improved. Easier block contexts, pose/scene/order correlations are plausible explanations; no new test intervention conducted. |
| Channel and timing | Packet/block/software-index provenance exact; host packet receipt used | Physical firing channel and per-point firing times unverified; no beam-failure or hardware-timing claim. |
| Loss realism | Packet deletions generated independently or using frozen burst32 blocks | Simulated stress tests, not naturally measured network loss or fitted fault distribution. |
| Decoder/export | Pinned decoder scan membership, callback policy and195ms export selection | Software-dependent operational results; do not infer universal sensor behavior. |
| Statistics | Overlapping2s windows, variants and3x5seed pairs reuse same32takes | Descriptive variation; no participant-level p-values, confidence intervals or equivalence. |
| Selection/history | Extensive development and calibration preceded test; R0 exposure and restart documented | No test-driven model updates, but implementation correction and history must be disclosed. |
| Labels | Four activity labels include lying | No fall-event annotations; lying must not be called a fall. |

Evidence versus hypotheses is explicit: the numerical performance and software checks
are observations; causal spatial/context explanations remain hypotheses. Development
diagnostics used different fixed physical batch sizes from operational inference, so
their clean scores are contextual diagnostics rather than exact inference parity tests.
See VALIDITY_EVIDENCE.csv for exact diagnostic group means and source row selectors.
No new test-driven centering, scene removal, label probing or condition selection occurs.
