"""Recompute recorded scores and independently verify the sanitized review ZIP."""

import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_007"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    records = list(csv.DictReader((ROOT / "reports/phase_007/TRAINING_RUNS.csv").open()))
    assert len(records) == 42
    assignments = json.loads((ROOT / "outputs/phase_005/partition.local.json").read_text())
    roles = {r["take"]: r["role"] for r in assignments}
    for row in records:
        folder = OUT / "runs" / f"{row['family']}_s{row['seed']}_lr{float(row['learning_rate']):g}"
        pred = np.load(folder / "validation_predictions.local.npz")
        assert len(pred["targets"]) == 6076
        assert all(roles[str(t)] == "validation" for t in pred["takes"])
        assert np.isfinite(pred["probabilities"]).all()
        assert np.allclose(pred["probabilities"].sum(1), 1, atol=1e-6)
        scores = []
        for condition in ["clean", "A10", "B10", "C10", "A25", "B25", "C25"]:
            choose = pred["conditions"] == condition
            assert int(choose.sum()) == 868
            takes = pred["takes"][choose]
            assert len(np.unique(takes)) == 31
            sizes = Counter(takes)
            weights = np.array([1 / sizes[t] for t in takes])
            score = f1_score(
                pred["targets"][choose],
                pred["probabilities"][choose].argmax(1),
                labels=[0, 1, 2, 3],
                average="macro",
                sample_weight=weights,
                zero_division=0,
            )
            scores.append(score)
        assert abs(float(np.mean(scores)) - float(row["score"])) < 1e-12
        assert digest(folder / "best.pt") == row["checkpoint_sha256"]
    for filename in ["historical_integrity.local.json", "training_source_lock.json"]:
        frozen = json.loads((OUT / filename).read_text())
        assert all(digest(ROOT / path) == expected for path, expected in frozen.items())
    archive = ROOT / "artifacts/phase_007_review.zip"
    expected = archive.with_suffix(".zip.sha256").read_text().split()[0]
    assert digest(archive) == expected
    required = [
        "REPORT.md",
        "ACCEPTANCE.json",
        "V1_FAILURE_ANALYSIS.md",
        "REVISED_ARCHITECTURE.md",
        "MATHEMATICAL_FORMULATION.md",
        "BACKBONE_PARITY_VALIDATION.md",
        "EXPERIMENTAL_PROTOCOL.md",
        "ABLATION_RESULTS.csv",
        "TRAINING_RUNS.csv",
        "MODEL_COMPARISON.csv",
        "CONDITION_COMPARISON.csv",
        "PER_CLASS_RESULTS.csv",
        "PAIRED_EFFECTS.csv",
        "SEED_SENSITIVITY.csv",
        "SHORTCUT_DIAGNOSTICS.md",
        "SHORTCUT_DIAGNOSTICS.csv",
        "MODEL_COMPLEXITY.csv",
        "RESOURCE_USAGE.json",
        "MODEL_SELECTION.md",
        "SCIENTIFIC_DECISION.md",
        "LIMITATIONS.md",
        "TEST_RESULTS.txt",
        "RUN_PROVENANCE.json",
        "FILE_MANIFEST_SHA256.txt",
        "HANDOFF.md",
    ]
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        names = zipped.namelist()
        assert len(names) == len(set(names))
        assert all("reports/phase_007/" + name in names for name in required)
        assert all(
            Path(name).suffix in {".py", ".md", ".csv", ".json", ".txt", ".png", ".yaml"}
            for name in names
        )
        assert all(not name.startswith(("data/", "outputs/", ".git/")) for name in names)
        entries = zipped.read("reports/phase_007/FILE_MANIFEST_SHA256.txt").decode().splitlines()
        assert len(entries) == len(names) - 1
        for line in entries:
            expected_hash, name = line.split("  ", 1)
            assert hashlib.sha256(zipped.read(name)).hexdigest() == expected_hash
        assert (
            zipped.read("reports/phase_007/REPORT.md")
            == (ROOT / "reports/phase_007/REPORT.md").read_bytes()
        )
        private_names = [r["take"].encode() for r in assignments]
        for name in names:
            if Path(name).suffix != ".png":
                payload = zipped.read(name)
                assert all(take not in payload for take in private_names), name
        acceptance = json.loads(zipped.read("reports/phase_007/ACCEPTANCE.json"))
        assert acceptance["scientific_decision"] == "BENCHMARK_FIRST_RECOMMENDED"
        assert not acceptance["calibration_test_purged_opened"]
    result = {
        "scores_recomputed": len(records),
        "archive_entries": len(names),
        "internal_hashes_verified": len(entries),
        "crc_errors": 0,
        "mandatory_files": len(required),
        "report_identical": True,
        "detached_sha256": digest(archive),
        "historical_files_unchanged": len(
            json.loads((OUT / "historical_integrity.local.json").read_text())
        ),
        "recording_identifiers_absent": True,
        "passed": True,
    }
    (OUT / "review_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
