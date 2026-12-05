"""Filesystem boundary for the explicitly authorized dataset and separate audit outputs."""

from pathlib import Path


def validate_paths(root: Path, config: dict):
    root = root.resolve()
    data = (root / config["dataset_root"]).resolve()
    output = (root / config["output_root"]).resolve()
    reports = (root / config["report_root"]).resolve()
    if data != root / "data/raw/WorkLiDAR-201":
        raise ValueError("Only the registered WorkLiDAR-201 dataset is authorized")
    protected = [root / name for name in ("data/raw", "references", "reports/phase_000", ".git")]
    for path in (output, reports):
        if not path.is_relative_to(root) or any(
            path.is_relative_to(p) or p.is_relative_to(path) for p in protected
        ):
            raise ValueError("Audit output overlaps a protected resource or escapes workspace")
    if output.is_relative_to(reports) or reports.is_relative_to(output):
        raise ValueError("Private outputs and sanitized reports must be separate")
    return data, output, reports
