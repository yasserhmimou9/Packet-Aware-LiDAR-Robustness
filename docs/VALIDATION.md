# Phase011-R1 validation

R1 installation was executed in a new isolated environment from the frozen uv.lock,
offline with dev/geometry extras. The installed package metadata reports MIT; version
remains1.0.0 and import namespace remains lidar_debias. All scientific dependency pins,
configurations, source algorithms, frozen model/seed/metric choices and results are unchanged.

Executed:CPU synthetic smoke; complete existing/applicable test suite (240passed,
1CUDA-only skipped); actual RF float64 assignment/fallback test; independent archived
primary15pairs and C-B; all19critical source hashes; official CFF1.2.0 schema plus licence
identifiers; Ruff lint and formatting of new packaging code; controlled-access CLIplan;
licence-text/holder/scope consistency; full clean-payload secret/private-path/hash scans.
Third-party decoder tests use only synthetic packets in the private validation copy.

No original participant recording, purged observation, trained checkpoint or actual
final-test prediction pipeline was loaded/executed. Full Level3 reproduction, new
recognition training, recalibration, actual corruptions/predictions, remote CI and
publication were NOT executed. Prior Phase011 proof remains preserved unchanged.
The public package is sufficient for Levels1/2, not the full original benchmark.
