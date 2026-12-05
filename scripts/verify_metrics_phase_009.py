"""Independent sklearn confusion,seed pairing and direct frozen-threshold sums."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"
REPORT = ROOT / "reports/phase_009"


def read(path):
    return json.loads(path.read_text())


def main():
    started = time.perf_counter()
    assignments = read(ROOT / "outputs/phase_005/partition.local.json")
    test = sorted([r for r in assignments if r["role"] == "test"], key=lambda r: r["take"])
    assert len(test) == 32
    folders = [OUT / "predictions" / r["take"] for r in test]
    manifest = read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")["models"]
    frozen_manifest = read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")
    assert (
        sha256_file(ROOT / "outputs/phase_006/normalizer.local.json")
        == frozen_manifest["normalizer_sha256"]
    )
    assert (
        sha256_file(ROOT / "outputs/phase_005/partition.local.json")
        == frozen_manifest["partition_sha256"]
    )
    gate = read(OUT / "execution_manifest.json")
    assert sha256_file(ROOT / "configs/phase_009.yaml") == gate["config_sha256"]
    assert sha256_file(ROOT / "src/lidar_debias/development/pipeline.py") == gate["replay_sha256"]
    assert sha256_file(ROOT / "scripts/native_loss_replay.cjs") == gate["bridge_sha256"]
    decoder = (
        ROOT / "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js"
    )
    assert sha256_file(decoder) == gate["decoder_sha256"]
    recognition = pd.read_csv(
        REPORT / "FINAL_RECOGNITION_RESULTS.csv",
        dtype={"model_seed": str},
        float_precision="round_trip",
    )
    selective = pd.read_csv(
        REPORT / "SELECTIVE_RESULTS.csv", dtype={"model_seed": str}, float_precision="round_trip"
    )
    confusions = pd.read_csv(
        REPORT / "CONFUSION_MATRICES.csv", dtype={"model_seed": str}, float_precision="round_trip"
    )
    rc = pd.read_csv(
        REPORT / "RISK_COVERAGE_RESULTS.csv",
        dtype={"model_seed": str},
        float_precision="round_trip",
    )
    rc_lookup = rc.groupby(["condition", "model", "model_seed", "method"])[
        ["aurc", "partial_aurc", "maximum_coverage", "shared_domain_max"]
    ].first()
    common = read(REPORT / "COMMON_COVERAGE_DOMAINS.json")["minimum"]
    temps = pd.read_csv(
        ROOT / "reports/phase_008/TEMPERATURE_PARAMETERS.csv",
        dtype={"seed": str},
        float_precision="round_trip",
    )
    thresholds = pd.read_csv(
        ROOT / "reports/phase_008/SELECTIVE_THRESHOLDS.csv",
        dtype={"seed": str},
        float_precision="round_trip",
    )
    keys = sorted(p.stem for p in folders[0].glob("*.npz"))
    expected_keys = {"clean_C"} | {
        f"{mechanism}_r{rate}_s{seed}_{arm}"
        for mechanism in ["independent", "burst"]
        for rate in [10, 25, 50]
        for seed in range(8090101, 8090106)
        for arm in ["A", "B", "C"]
    }
    assert set(keys) == expected_keys
    assert len(keys) == 91 and len(recognition) == 25 * 91
    primary = {}
    complete_masks = 0
    checked_scores = checked_thresholds = checked_curves = 0
    observed_domains = []
    clean_anchors = []
    for folder in folders:
        with np.load(folder / "clean_C.npz") as data:
            clean_anchors.append(data["anchor_offsets_ms"].copy())
    for folder, _row in zip(folders, test, strict=True):
        assert len(list(folder.glob("*.npz"))) == 91
        assert {p.stem for p in folder.glob("*.npz")} == expected_keys
        assert read(folder / "complete.json")["raw_unchanged"]
        assert read(folder / "independent_audit.local.json")["passed"]
        masks = list(folder.glob("*.mask.local.json"))
        assert len(masks) == 31
        complete_masks += len(masks) - 1
        for mask in masks:
            base = mask.name.removesuffix(".mask.local.json")
            arms = ["C"] if base == "clean" else ["A", "B", "C"]
            meta = [read(folder / f"{base}_{arm}.json") for arm in arms]
            assert all(r["mask_sha256"] == sha256_file(mask) for r in meta)
            if len(meta) == 3:
                assert meta[0]["full_window_point_budgets"] == meta[1]["full_window_point_budgets"]
                assert [a["retained_sampled_points"] for a in meta[0]["audits"]] == [
                    b["retained_sampled_points"] for b in meta[1]["audits"]
                ]
                with np.load(folder / f"{base}_A.npz") as a, np.load(folder / f"{base}_B.npz") as b:
                    assert np.array_equal(a["available"], b["available"])
    assert complete_masks == 960
    for key in keys:
        arrays = [np.load(folder / f"{key}.npz") for folder in folders]
        assert all(data["logits"].dtype == np.float64 for data in arrays)
        for i, data in enumerate(arrays):
            assert data["logits"].shape == (25, len(clean_anchors[i]), 4)
            assert np.array_equal(data["anchor_offsets_ms"], clean_anchors[i])
            assert np.array_equal(
                clean_anchors[i], np.arange(3000, 3000 + 1000 * len(clean_anchors[i]), 1000)
            )
            expected_label = ["standing", "walking", "sitting", "lying"].index(test[i]["activity"])
            assert np.all(data["labels"] == expected_label)
        labels = np.concatenate([data["labels"] for data in arrays])
        available = np.concatenate([data["available"] for data in arrays])
        weights = np.concatenate(
            [np.full(len(data["labels"]), 1 / (32 * len(data["labels"]))) for data in arrays]
        )
        assert abs(weights.sum() - 1) < 1e-12
        observed_domains.append(float(weights[available].sum()))
        for model_index, model in enumerate(manifest):
            name, seed = model["model"], str(model["seed"])
            logits = np.concatenate([data["logits"][model_index] for data in arrays]).astype("f8")
            assert np.isfinite(logits).all()
            logits[~available] = np.log(0.25)
            predicted = logits.argmax(1)
            cm = confusion_matrix(
                labels, predicted, labels=[0, 1, 2, 3], sample_weight=32 * weights
            )
            score = f1_score(
                labels,
                predicted,
                labels=[0, 1, 2, 3],
                sample_weight=weights,
                average="macro",
                zero_division=0,
            )
            recorded = recognition[
                (recognition.condition == key)
                & (recognition.model == name)
                & (recognition.model_seed == seed)
            ]
            assert len(recorded) == 1 and abs(recorded.iloc[0].macro_f1 - score) < 1e-12
            rows = confusions[
                (confusions.condition == key)
                & (confusions.model == name)
                & (confusions.model_seed == seed)
            ]
            matrix = rows.pivot(
                index="true_class", columns="predicted_class", values="take_equal_count"
            ).to_numpy()
            assert np.allclose(cm, matrix, atol=1e-11, rtol=0)
            assert abs(recorded.iloc[0].empty_frequency - weights[~available].sum()) < 1e-12
            checked_scores += 1
            if name == "P1" and key.startswith("burst_r50_"):
                primary[seed, key] = score
            temperature = float(
                temps[(temps.model == name) & (temps.seed == seed)].iloc[0].temperature
            )
            probabilities = softmax(logits, axis=1)
            ordered = np.sort(probabilities, axis=1)
            confidence = {
                "msp": probabilities.max(1),
                "margin": ordered[:, -1] - ordered[:, -2],
                "entropy": np.sum(probabilities * np.log(np.maximum(probabilities, 1e-30)), axis=1),
                "temperature": softmax(logits / temperature, axis=1).max(1),
            }
            error = predicted != labels
            for method, score_values in confidence.items():
                eligible = score_values[available]
                if len(eligible):
                    _, inverse = np.unique(eligible, return_inverse=True)
                    grouped_mass = np.bincount(inverse, weights=weights[available])[::-1]
                    grouped_error = np.bincount(
                        inverse, weights=weights[available] * error[available]
                    )[::-1]
                    mass = np.cumsum(grouped_mass)
                    risks = np.cumsum(grouped_error) / mass
                    starts = np.r_[0.0, mass[:-1]]
                    area = float(np.dot(grouped_mass, risks))
                    partial = float(
                        np.dot(np.minimum(mass, common) - np.minimum(starts, common), risks)
                    )
                    maximum = float(mass[-1])
                else:
                    area, partial, maximum = 0.0, 0.0, 0.0
                recorded_curve = rc_lookup.loc[(key, name, seed, method)]
                assert abs(recorded_curve.aurc - area) < 1e-10
                assert abs(recorded_curve.partial_aurc - partial) < 1e-10
                assert abs(recorded_curve.maximum_coverage - maximum) < 1e-10
                assert abs(recorded_curve.shared_domain_max - common) < 1e-12
                checked_curves += 1
            operational = selective[
                (selective.condition == key)
                & (selective.model == name)
                & (selective.model_seed == seed)
            ]
            assert len(operational) == 12
            for row in operational.itertuples():
                frozen = thresholds[
                    (thresholds.model == name)
                    & (thresholds.seed == seed)
                    & (thresholds.method == row.method)
                    & (thresholds.target == row.calibration_target)
                ].iloc[0]
                assert row.frozen_threshold == frozen.threshold
                accepted = (
                    available & (confidence[row.method] >= frozen.threshold)
                    if pd.notna(frozen.threshold)
                    else np.zeros(len(available), bool)
                )
                mass = weights[accepted].sum()
                assert abs(mass - row.coverage) < 1e-12
                if mass:
                    risk = np.sum(weights[accepted] * error[accepted]) / mass
                    assert abs(risk - row.risk) < 1e-12
                else:
                    assert pd.isna(row.risk)
                assert not accepted[~available].any()
                checked_thresholds += 1
        for data in arrays:
            data.close()
        print("Independent metrics verified", key, flush=True)
    pairs = pd.read_csv(
        REPORT / "PRIMARY_PAIRED_SEED_EFFECTS.csv",
        dtype={"model_seed": str},
        float_precision="round_trip",
    )
    effects = []
    for row in pairs.itertuples():
        base = f"burst_r50_s{row.corruption_seed}"
        value = primary[row.model_seed, base + "_A"] - primary[row.model_seed, base + "_C"]
        assert abs(value - row.A_minus_C) < 1e-12
        effects.append(value)
    assert len(effects) == 15
    assert abs(min(observed_domains) - common) < 1e-12
    endpoint = pd.read_csv(REPORT / "PRIMARY_ENDPOINT.csv", float_precision="round_trip").iloc[0]
    assert abs(np.mean(effects) - endpoint.delta_A_minus_C) < 1e-12
    for filename in [
        "execution_source_lock.json",
        "analysis_source_lock.json",
        "historical_integrity.local.json",
        "audit_source_lock.json",
    ]:
        assert all(sha256_file(ROOT / p) == h for p, h in read(OUT / filename).items())
    original_lock = read(ROOT / "outputs/phase_009/execution_source_lock.json")
    for path, expected in original_lock.items():
        preserved = (
            ROOT / "outputs/phase_009/original_source" / path
            if path == "scripts/run_phase_009.py"
            else ROOT / path
        )
        assert sha256_file(preserved) == expected
    lock = read(ROOT / "reports/phase_008/FINAL_BENCHMARK_LOCK.json")
    assert all(sha256_file(ROOT / p) == h for p, h in lock["components"].items())
    for model in manifest:
        assert all(sha256_file(ROOT / p) == h for p, h in model["paths"].items())
    result = {
        "passed": True,
        "recognition_scores_and_confusions_recomputed": checked_scores,
        "frozen_threshold_applications_recomputed": checked_thresholds,
        "exact_aurc_and_shared_domain_integrals_recomputed": checked_curves,
        "primary_pairs_recomputed": 15,
        "preserved_original_attempt_sources_verified": len(original_lock),
        "paired_packet_masks": complete_masks,
        "case_files": 32 * 91,
        "take_instance_evaluations": 72800,
        "primary_delta": float(np.mean(effects)),
        "seconds": time.perf_counter() - started,
    }
    (OUT / "independent_metrics_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
