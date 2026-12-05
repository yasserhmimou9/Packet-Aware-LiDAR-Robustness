# Aggregate verification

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
