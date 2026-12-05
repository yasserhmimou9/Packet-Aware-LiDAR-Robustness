# First-attempt exposure and R1 precision correction

The final benchmark was not one uninterrupted attempt. The original Phase009 attempt
read test data, completed five takes and persisted additional cases from a partial
sixth: 456 prediction files. These initial exposures and excluded predictions remain
unchanged in outputs/phase_009/predictions, along with its source lock and original
runner snapshot. They are hashed separately in PREDICTION_HASHES.json, with private
path mapping under outputs/phase_010. No exclusion hides this initial exposure.

A shared float32 output buffer unnecessarily rounded Random Forest float64 log
probabilities relative to the Phase008 contract. Code inspection identified the issue
before aggregate recognition scores or the primary contrast were inspected to choose
the correction, as recorded contemporaneously in Phase009 SOURCE_REVISION.md.
R1 restores a float64 buffer; float32 neural values are exactly representable in it.
RF assignments assert equality with direct sklearn output; uniform fallback is
log(0.25) in float64. Synthetic shared/unshared parity and empty handling were checked
before the restarted R1 invocation read captures.

All 32 takes and all 2912 cases were restarted in revision_001. No architecture,
weights, temperature, threshold, seed, partition, condition or primary estimand changed.
Invocation-local 'test_not_opened_yet' flags do not erase original test exposure.

Phase010 reads only the accepted archive's confusion/aggregate tables for the endpoint;
those bytes reconcile with the independently verified Phase009 R1 tables. The Phase009
independent metrics verifier recomputed all2275confusions from R1 predictions only.
Phase010 verifies that provenance, counts all2912 R1 predictions/32complete markers,
hashes them separately from all456 excluded files, and confirms frozen model hashes.
There is no concatenation or fallback to the original prediction directory. This is
an auditable exclusion following an implementation correction, not a claim of no exposure.


The release retains float64 RF output handling byte-identically in inference_r1.py. The CPU release test executes that actual RF assignment using a synthetic probability stub and temporarily rerouted device plumbing; it does not claim CUDA neural/checkpoint reproduction. First-attempt predictions remain private and excluded, not distributed.
