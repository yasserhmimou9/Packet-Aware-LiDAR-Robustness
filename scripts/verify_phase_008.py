"""Independent weighted calibration, frozen-artifact and ZIP verification."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_008"
REPORT = ROOT / "reports/phase_008"


def main():
    labels, weights, present = [], [], []
    for folder in sorted((OUT / "cache").iterdir()):
        if not (folder / "index.local.json").exists():
            continue
        meta = json.loads((folder / "index.local.json").read_text())
        assert meta["role"] == "calibration"
        mask = np.load(folder / "observation_mask.npy", mmap_mode="r")
        for anchor in range(meta["anchors"]):
            for condition in ["clean", "A10", "B10", "C10", "A25", "B25", "C25"]:
                labels.append(meta["label"])
                weights.append(1 / (7 * 33 * meta["anchors"]))
                present.append(mask[meta["conditions"][condition] + anchor].any())
    labels, weights, present = np.array(labels), np.array(weights), np.array(present)
    assert abs(weights.sum() - 1) < 1e-12
    temps = pd.read_csv(
        REPORT / "TEMPERATURE_PARAMETERS.csv", dtype={"seed": str}, float_precision="round_trip"
    )
    thresholds = pd.read_csv(
        REPORT / "SELECTIVE_THRESHOLDS.csv", dtype={"seed": str}, float_precision="round_trip"
    )
    for row in temps.itertuples():
        logits = np.load(OUT / "predictions" / f"{row.model}_{row.seed}.npz")["logits"].astype("f8")
        logits[~present] = np.log(0.25)

        def nll(t, logits=logits):
            z = logits / t
            return np.sum(weights * (logsumexp(z, axis=1) - z[np.arange(len(z)), labels]))

        assert abs(nll(row.temperature) - row.weighted_fit_nll) < 1e-10
        assert nll(row.temperature) <= nll(1) + 1e-8
        p, pt = softmax(logits, axis=1), softmax(logits / row.temperature, axis=1)
        sortedp = np.sort(p, axis=1)
        confidence = {
            "msp": p.max(1),
            "margin": sortedp[:, -1] - sortedp[:, -2],
            "entropy": np.sum(p * np.log(np.maximum(p, 1e-30)), axis=1),
            "temperature": pt.max(1),
        }
        error = p.argmax(1) != labels
        for threshold in thresholds[
            (thresholds.model == row.model) & (thresholds.seed == row.seed)
        ].itertuples():
            accepted = present & (confidence[threshold.method] >= threshold.threshold)
            coverage = weights[accepted].sum()
            assert abs(coverage - threshold.coverage) < 1e-10
            if coverage:
                assert (
                    abs(np.sum(weights[accepted] * error[accepted]) / coverage - threshold.risk)
                    < 1e-10
                )
            assert not accepted[~present].any()
    frozen = json.loads((REPORT / "FROZEN_MODEL_MANIFEST.json").read_text())
    assert (
        sha256_file(ROOT / "outputs/phase_006/normalizer.local.json") == frozen["normalizer_sha256"]
    )
    assert (
        sha256_file(ROOT / "outputs/phase_005/partition.local.json") == frozen["partition_sha256"]
    )
    for model in frozen["models"]:
        for path, expected in model["paths"].items():
            assert sha256_file(ROOT / path) == expected
    lock = json.loads((REPORT / "FINAL_BENCHMARK_LOCK.json").read_text())
    assert all(
        sha256_file(ROOT / path) == expected for path, expected in lock["components"].items()
    )
    assert (
        hashlib.sha256(json.dumps(lock["components"], sort_keys=True).encode()).hexdigest()
        == lock["composite_sha256"]
    )
    archive = ROOT / "artifacts/phase_008_review.zip"
    assert sha256_file(archive) == archive.with_suffix(".zip.sha256").read_text().split()[0]
    private = [
        r["take"].encode()
        for r in json.loads((ROOT / "outputs/phase_005/partition.local.json").read_text())
    ]
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        names = zipped.namelist()
        lines = zipped.read("reports/phase_008/FILE_MANIFEST_SHA256.txt").decode().splitlines()
        assert len(lines) == len(names) - 1
        for line in lines:
            expected, name = line.split("  ", 1)
            assert hashlib.sha256(zipped.read(name)).hexdigest() == expected
        assert zipped.read("reports/phase_008/REPORT.md") == (REPORT / "REPORT.md").read_bytes()
        for name in names:
            assert Path(name).suffix in {".py", ".md", ".json", ".csv", ".txt", ".png", ".yaml"}
            assert not name.startswith(("outputs/", "data/", ".git/"))
            if not name.endswith(".png"):
                payload = zipped.read(name)
                assert all(take not in payload for take in private), name
    result = {
        "passed": True,
        "calibration_models_recomputed": len(temps),
        "thresholds_recomputed": len(thresholds),
        "archive_entries": len(names),
        "internal_hashes_verified": len(lines),
        "crc_errors": 0,
        "report_identical": True,
        "sha256": sha256_file(archive),
        "final_protocol_lock": lock["composite_sha256"],
    }
    (OUT / "review_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
