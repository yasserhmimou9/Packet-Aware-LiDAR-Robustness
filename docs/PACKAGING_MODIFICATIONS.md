# Packaging changes versus scientific implementation

Original project files are unchanged. Release candidates are copies with source/release
SHA256 mappings. Core recognition, decoder integration, corruption, causal construction,
normalization, calibration and weighted metric implementations retain their numerical
algorithms. Only documentary absolute project-root strings are redacted where needed;
these files and checksums are identified in SOURCE_TO_RELEASE_MAPPING.csv. Synthetic
adversarial paths remain fixtures, not real user paths.

The distribution name/version become packet-aware-lidar-robustness1.0.0(proposed); import
name lidar_debias and the legacy version constant are retained. New release_tools imports
preserved Phase010 plotting/table functions and routes only aggregate input/output paths.
No algorithm replacement, RNG change, metric change or unfrozen classifier is introduced.
Two private-attachment/governance-writing administrative scripts are excluded, not rewritten
to manufacture approvals. Actual configurations and prerequisite contracts are retained.

Original source formatting is preserved for exact source hashes; original frozen files
are excluded from automatic formatter rewrites. All original sources undergo Ruff lint
and Python import/test checks. New release adapters/conftest/test files undergo full
Ruff formatting. This distinction is recorded, not a claim that archived source was
reformatted or that source-integrity locks can be silently refreshed. The optional test
collection hook explicitly skips external-decoder tests only when source is missing.

The dependency lock's project root name/version is updated; all other pinned package
versions/sources/dependency edges are verified unchanged. CI is prospective only. External
decoder installation and Level3 executions require a separate private workspace; they
are never implicitly launched by import, smoke, verification or package installation.


## Phase011-R1 scope update

MIT/CC BY4.0 rightsholder approval is confirmed by the project leader. See LICENCE_SCOPE.md and CONTROLLED_ACCESS.md. Earlier Phase011 pending-licence wording is historical, not a current restriction on the licensed first-party material. No excluded material is relicensed; no remote publication occurred.


Phase011-R1 changes only licence/attribution/scope/access documentation, release metadata, integrity manifests and one packaging-test assertion. tests/test_release.py now expects the MIT licence field while still forbidding fabricated DOI, release date and repository URL. All historical project and Phase011 files remain unchanged. No numerical test or scientific implementation was modified.

## GitHub LFS distribution adaptation

The large RISK_COVERAGE_RESULTS.csv file is distributed
through Git LFS. Its original SHA-256 checksum is preserved.
The .gitattributes file disables automatic line-ending
conversion, and the CI checkout enables LFS retrieval.
Only distribution configuration and integrity metadata
are updated. Scientific source files and experimental
results remain unchanged. The Phase 011-R1 historical
mapping is retained as a record of the original candidate.
The root SHA256SUMS.txt describes the updated payload.
