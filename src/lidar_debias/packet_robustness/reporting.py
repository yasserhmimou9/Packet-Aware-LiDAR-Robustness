"""Nested descriptive aggregation and aggregate-only review allowlist."""

from pathlib import PurePosixPath


def recording_summaries(frame, metrics):
    """Five seeds collapse inside each take before any six-take summaries."""
    if frame.duplicated(["category", "model", "rate", "seed"]).any():
        raise ValueError("Duplicate take/condition/seed")
    grouped = frame.groupby(["category", "model", "rate"], sort=True)
    result = grouped[metrics].median().reset_index()
    result["seed_replicates"] = grouped.size().to_numpy()
    return result


def across_recordings(frame, metrics):
    if frame.duplicated(["category", "model", "rate"]).any():
        raise ValueError("Aggregate seeds before recording-level comparison")
    return frame.groupby(["model", "rate"])[metrics].agg(["median", "min", "max", "count"])


def allowed_review_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or any(x in {"", ".", "..", "__pycache__"} for x in name.split("/")):
        return False
    if ":" in name or "\\" in name:
        return False
    if name in {
        "AGENTS.md",
        "pyproject.toml",
        "uv.lock",
        "configs/phase_003b.yaml",
        "docs/decisions/PHASE_003B_AUTHORIZATION.md",
        "scripts/native_loss_replay.cjs",
        "scripts/reference_decoder_bridge.cjs",
    }:
        return True
    if p.parts[0] in {"src", "scripts", "tests"} and p.suffix == ".py":
        return True
    if len(p.parts) == 3 and p.parts[:2] == ("reports", "phase_003b"):
        return p.name in {
            "REPORT.md",
            "ACCEPTANCE.json",
            "EXECUTIVE_SUMMARY.md",
            "GOVERNANCE_CHECKPOINT.md",
            "EXPERIMENTAL_PROTOCOL.md",
            "CORRUPTION_SPECIFICATION.md",
            "CONTROL_VALIDATION.md",
            "GEOMETRIC_RESULTS.md",
            "TEMPORAL_RESULTS.md",
            "PROVENANCE_RESULTS.md",
            "PAIRED_ANALYSIS.md",
            "SCIENTIFIC_DECISION.md",
            "LIMITATIONS.md",
            "RESOURCE_USAGE.json",
            "TEST_RESULTS.txt",
            "RUN_PROVENANCE.json",
            "FILE_MANIFEST_SHA256.txt",
            "HANDOFF.md",
            "PRESERVATION_BASELINE.json",
            "PRESERVATION_RESULT.json",
            "PROTOCOL_FREEZE.json",
            "RESULT_COUNTS.json",
            "PAIRED_BY_RECORDING.csv",
            "PAIRED_BY_SEED.csv",
            "TEMPORAL_BY_RECORDING.csv",
            "MEMBERSHIP_BY_RECORDING.csv",
            "PACKET_MASK_AGGREGATES.csv",
            "PROVENANCE_AGGREGATES.csv",
            "CONTROL_AGGREGATES.csv",
            "CALLBACK_ANCHOR_AGGREGATES.csv",
            "RESOURCE_COMMANDS.csv",
            "FAILURE_AGGREGATES.csv",
            "EXPERIMENT_AGGREGATES.csv",
            "AUTHORIZATION_PROVENANCE.json",
            "CONDITION_SUMMARY.csv",
            "ACTIVITY_CONSISTENCY.csv",
            "NATIVE_OBSERVATION_AGGREGATES.csv",
            "ROI_REFERENCE_COVERAGE.csv",
            "RETENTION_DISTRIBUTION_BY_RECORDING.csv",
        }
    return (
        len(p.parts) == 4
        and p.parts[:3] == ("reports", "phase_003b", "figures")
        and p.suffix == ".png"
        and p.stem
        in {
            "random_structured",
            "budget_coverage",
            "severity_observations",
            "independent_burst",
            "fixed_native",
            "recording_effects",
        }
    )
