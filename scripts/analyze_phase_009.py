"""Locked take-equal metrics; never fit models,temperature or deployment thresholds."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lidar_debias.final_benchmark.analysis.metrics import (
    confidence_scores,
    curve,
    frozen_threshold,
    probability_metrics,
)
from lidar_debias.reproducibility import sha256_file
from lidar_debias.training.metrics import metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"
REPORT = ROOT / "reports/phase_009"


def read(path):
    return json.loads(path.read_text())


def save(name, rows):
    pd.DataFrame(rows).to_csv(REPORT / name, index=False)


def main():
    started = time.perf_counter()
    assert read(OUT / "execution_complete.json")["evaluations"] == 72800
    assert read(OUT / "independent_pipeline_audit.json")["all_budgets_and_availability_verified"]
    source_paths = [
        Path(__file__),
        *list((ROOT / "src/lidar_debias/final_benchmark/analysis").glob("*.py")),
    ]
    source_lock = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in source_paths}
    target = OUT / "analysis_source_lock.json"
    if target.exists():
        assert read(target) == source_lock
    else:
        target.write_text(json.dumps(source_lock, indent=2))
    manifest = read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")["models"]
    assignments = read(ROOT / "outputs/phase_005/partition.local.json")
    testrows = sorted([r for r in assignments if r["role"] == "test"], key=lambda r: r["take"])
    folders = [OUT / "predictions" / r["take"] for r in testrows]
    assert all(read(f / "complete.json")["cases"] == 91 for f in folders)
    keys = sorted(p.stem for p in folders[0].glob("*.npz"))
    assert len(keys) == 91
    clean_window_counts = [
        float(np.mean(read(folder / "clean_C.json")["full_window_point_budgets"]))
        for folder in folders
    ]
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
    availability = {}
    for key in keys:
        mass = 0.0
        for folder in folders:
            with np.load(folder / f"{key}.npz") as data:
                mass += data["available"].mean() / 32
        availability[key] = float(mass)
    shared_max = min(availability.values())
    assert 0 <= shared_max <= 1 + 1e-12
    (REPORT / "COMMON_COVERAGE_DOMAINS.json").write_text(
        json.dumps(
            {
                "policy": "global shared[0,min weighted nonempty coverage across91 conditions]",
                "minimum": shared_max,
                "maximum": max(availability.values()),
                "all_domains_identical": max(availability.values()) - shared_max <= 1e-12,
            },
            indent=2,
        )
    )
    recognition, classes, confusions, selective, perclass, curves, probabilities = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    completeness, budgets, temporal, resource, recordvariation, blocks = [], [], [], [], [], []
    private_recordings = []
    for key in keys:
        zs, ys, ws, ts, ms = [], [], [], [], []
        metarows = []
        for take_index, folder in enumerate(folders):
            meta = read(folder / f"{key}.json")
            assert sha256_file(folder / f"{key}.npz") == meta["prediction_sha256"]
            with np.load(folder / f"{key}.npz") as data:
                n = len(data["labels"])
                zs.append(data["logits"].astype("f8"))
                ys.extend(data["labels"].tolist())
                ms.extend(data["available"].tolist())
                ws.extend([1 / (32 * n)] * n)
                ts.extend([take_index] * n)
            metarows.append(meta)
        logits = np.concatenate(zs, axis=1)
        labels, weights, takes, available = np.array(ys), np.array(ws), np.array(ts), np.array(ms)
        m = metarows[0]
        tags = {
            "condition": key,
            "mechanism": m["mechanism"],
            "rate": m["rate"],
            "corruption_seed": m["corruption_seed"],
            "arm": m["arm"],
        }
        completeness.append(
            tags
            | {
                "takes": 32,
                "model_instances": 25,
                "take_instance_evaluations": 800,
                "anchors_total": len(labels),
                "status": "COMPLETE",
            }
        )
        budgets.append(
            tags
            | {
                "masks": 0 if m["mechanism"] == "clean" else 32,
                "mean_realized_packet_loss": float(
                    np.mean([r["dropped_packets"] / r["packet_count"] for r in metarows])
                ),
                "min_realized_packet_loss": float(
                    min(r["dropped_packets"] / r["packet_count"] for r in metarows)
                ),
                "max_realized_packet_loss": float(
                    max(r["dropped_packets"] / r["packet_count"] for r in metarows)
                ),
                "mean_native_full_capture_reference_point_retention": float(
                    np.mean([r["retained_points"] / r["original_points"] for r in metarows])
                ),
                "mean_causal_window_points": float(
                    np.mean([np.mean(r["full_window_point_budgets"]) for r in metarows])
                ),
                "mean_causal_window_point_retention_vs_clean": float(
                    np.nanmean(
                        [
                            np.mean(r["full_window_point_budgets"]) / clean_window_counts[i]
                            if clean_window_counts[i] > 0
                            else np.nan
                            for i, r in enumerate(metarows)
                        ]
                    )
                ),
                "undefined_clean_retention_denominators": sum(v == 0 for v in clean_window_counts),
                "ab_budget_equal": all(r["ab_equal"] for r in metarows),
                "bc_identical_mask": all(r["bc_same_mask"] for r in metarows),
            }
        )
        audits = []
        for folder in folders:
            audit = read(folder / "independent_audit.local.json")["results"][key.rsplit("_", 1)[0]]
            measures = audit["native"] if m["arm"] in {"C", "clean"} else audit["fixed"]
            audits.append((audit, measures))
        temporal.append(
            tags
            | {
                "empty_frequency": float(weights[~available].sum()),
                "attainable_coverage": availability[key],
                "mean_available_observations": float(
                    np.mean([np.mean(a[1]["available_observations"]) for a in audits])
                ),
                "mean_causally_clipped_points": float(
                    np.mean([np.mean(a[1]["causally_clipped_points"]) for a in audits])
                ),
                "mean_maximum_export_gap_ms": float(
                    np.mean([np.mean(a[1]["maximum_export_gap_ms"]) for a in audits])
                ),
                "mean_native_scans_merged": float(
                    np.mean([a[0]["relation"]["native_scans_merged"] for a in audits])
                ),
                "mean_clean_scans_split": float(
                    np.mean([a[0]["relation"]["clean_scans_split"] for a in audits])
                ),
                "mean_callbacks": float(np.mean([r["callbacks"] for r in metarows])),
                "mean_exports": float(np.mean([r["exports"] for r in metarows])),
            }
        )
        resource.append(
            tags
            | {
                "preprocessing_seconds": sum(r["preprocessing_seconds"] for r in metarows),
                "inference_seconds": sum(r["inference_seconds"] for r in metarows),
                "replay_seconds_do_not_sum_across_arms": sum(r["replay_seconds"] for r in metarows),
                "max_gpu_allocated_bytes": max(r["gpu_allocated_peak"] for r in metarows),
                "max_gpu_reserved_bytes": max(r["gpu_reserved_peak"] for r in metarows),
            }
        )
        for index, model in enumerate(manifest):
            name, seed = model["model"], str(model["seed"])
            tag = tags | {"model": name, "model_seed": seed}
            z = logits[index]
            z[~available] = np.log(0.25)
            prediction = z.argmax(1)
            error = (prediction != labels).astype(float)
            observed = metrics(labels, prediction, takes)
            cm = np.array(observed["confusion"])
            recognition.append(
                tag
                | {
                    "macro_f1": observed["macro_f1"],
                    "balanced_accuracy": observed["balanced_accuracy"],
                    "accuracy": float(np.trace(cm) / cm.sum()),
                    "empty_frequency": float(weights[~available].sum()),
                    "takes": 32,
                    "windows": len(labels),
                }
            )
            for i in range(4):
                classes.append(
                    tag
                    | {
                        "class": i,
                        "precision": observed["precision"][i],
                        "recall": observed["recall"][i],
                        "f1": observed["f1"][i],
                    }
                )
                for j in range(4):
                    confusions.append(
                        tag | {"true_class": i, "predicted_class": j, "take_equal_count": cm[i, j]}
                    )
            values = []
            for take_index, row in enumerate(testrows):
                accuracy = float(
                    np.mean(prediction[takes == take_index] == labels[takes == take_index])
                )
                values.append(accuracy)
                private_recordings.append(
                    tag | {"take": row["take"], "block": row["block"], "accuracy": accuracy}
                )
            recordvariation.append(
                tag
                | {
                    "recording_accuracy_mean": np.mean(values),
                    "sd": np.std(values, ddof=1),
                    "minimum": min(values),
                    "q25": np.quantile(values, 0.25),
                    "median": np.median(values),
                    "q75": np.quantile(values, 0.75),
                    "maximum": max(values),
                }
            )
            for block_index, block in enumerate(sorted({r["block"] for r in testrows})):
                ids = [i for i, r in enumerate(testrows) if r["block"] == block]
                blocks.append(
                    tag
                    | {
                        "nominal_block_index": block_index,
                        "takes": len(ids),
                        "accuracy": float(np.mean(np.array(values)[ids])),
                        "verified_independent_session": False,
                    }
                )
            temperature = float(
                temps[(temps.model == name) & (temps.seed == seed)].iloc[0].temperature
            )
            p, scores = confidence_scores(z, temperature)
            for scaling, t in [("raw", 1.0), ("temperature", temperature)]:
                probabilities.append(
                    tag | {"scaling": scaling, **probability_metrics(z / t, labels, weights)}
                )
            for method, score in scores.items():
                integral, mass, risk = curve(score, error, weights, available, shared_max)
                grid = np.linspace(0, integral["maximum_coverage"], 101)
                for coverage in grid:
                    value = (
                        None
                        if not len(mass)
                        else float(risk[min(np.searchsorted(mass, coverage), len(risk) - 1)])
                    )
                    curves.append(
                        tag
                        | {
                            "method": method,
                            "coverage": coverage,
                            "retrospective_risk": value,
                            **integral,
                        }
                    )
                fitted = thresholds[
                    (thresholds.model == name)
                    & (thresholds.seed == seed)
                    & (thresholds.method == method)
                ]
                assert len(fitted) == 3
                for threshold in fitted.itertuples():
                    value = float(threshold.threshold) if pd.notna(threshold.threshold) else None
                    operational, pc = frozen_threshold(
                        score, error, weights, available, value, labels
                    )
                    selective.append(
                        tag
                        | {
                            "method": method,
                            "calibration_target": threshold.target,
                            "frozen_threshold": value,
                            "calibration_coverage": threshold.coverage,
                            **operational,
                        }
                    )
                    perclass.extend(
                        tag | {"method": method, "calibration_target": threshold.target, **row}
                        for row in pc
                    )
        print("Aggregated condition", key, flush=True)
    for name, rows in [
        ("FINAL_BENCHMARK_COMPLETENESS.csv", completeness),
        ("FINAL_RECOGNITION_RESULTS.csv", recognition),
        ("PER_CLASS_RESULTS.csv", classes),
        ("CONFUSION_MATRICES.csv", confusions),
        ("RECORDING_VARIATION.csv", recordvariation),
        ("NOMINAL_BLOCK_RESULTS.csv", blocks),
        ("REALIZED_LOSS_BUDGETS.csv", budgets),
        ("TEMPORAL_AVAILABILITY.csv", temporal),
        ("SELECTIVE_RESULTS.csv", selective),
        ("RISK_COVERAGE_RESULTS.csv", curves),
        ("CALIBRATION_TRANSFER_RESULTS.csv", probabilities),
        ("PER_CLASS_COVERAGE.csv", perclass),
        ("RESOURCE_USAGE.csv", resource),
    ]:
        save(name, rows)
    pd.DataFrame(private_recordings).to_csv(OUT / "recording_results.local.csv", index=False)
    df = pd.DataFrame(recognition)
    clean = df[df.mechanism == "clean"].set_index(["model", "model_seed"]).macro_f1.to_dict()
    df["degradation_from_clean"] = [
        clean[r.model, r.model_seed] - r.macro_f1 for r in df.itertuples()
    ]
    df.to_csv(REPORT / "FINAL_RECOGNITION_RESULTS.csv", index=False)
    grouping = ["model", "mechanism", "rate", "arm"]
    comparison = (
        df.groupby(grouping)[
            [
                "macro_f1",
                "balanced_accuracy",
                "accuracy",
                "degradation_from_clean",
                "empty_frequency",
            ]
        ]
        .mean()
        .reset_index()
    )
    comparison.to_csv(REPORT / "CONDITION_COMPARISON.csv", index=False)
    comparison["rank"] = comparison.groupby(["mechanism", "rate", "arm"]).macro_f1.rank(
        ascending=False, method="min"
    )
    comparison.to_csv(REPORT / "MODEL_RANKINGS.csv", index=False)
    for column, name in [
        ("model_seed", "MODEL_SEED_SENSITIVITY.csv"),
        ("corruption_seed", "CORRUPTION_SEED_SENSITIVITY.csv"),
    ]:
        df.groupby(grouping + [column])[["macro_f1", "accuracy"]].mean().to_csv(REPORT / name)
    paired = []
    primary = df[(df.model == "P1") & (df.mechanism == "burst") & (df.rate == 0.5)]
    for (seed, corruption), rows in primary.groupby(["model_seed", "corruption_seed"]):
        arm = rows.set_index("arm").macro_f1
        paired.append(
            {
                "model_seed": seed,
                "corruption_seed": corruption,
                "macro_f1_A": arm["A"],
                "macro_f1_B": arm["B"],
                "macro_f1_C": arm["C"],
                "A_minus_C": arm["A"] - arm["C"],
                "A_minus_B": arm["A"] - arm["B"],
                "B_minus_C": arm["B"] - arm["C"],
            }
        )
    assert len(paired) == 15
    save("PRIMARY_PAIRED_SEED_EFFECTS.csv", paired)
    differences = np.array([r["A_minus_C"] for r in paired])
    save(
        "PRIMARY_ENDPOINT.csv",
        [
            {
                "model": "P1",
                "mechanism": "burst32",
                "rate": 0.5,
                "horizon_ms": 2000,
                "paired_seeds": 15,
                "delta_A_minus_C": differences.mean(),
                "minimum": differences.min(),
                "maximum": differences.max(),
                "seed_sd_descriptive": differences.std(ddof=1),
                "positive_pairs": int((differences > 0).sum()),
                "negative_pairs": int((differences < 0).sum()),
            }
        ],
    )
    write = {
        "seconds": time.perf_counter() - started,
        "case_groups": 91,
        "model_condition_groups": len(df),
        "take_cases": 2912,
        "take_instance_evaluations": 72800,
        "global_shared_coverage": shared_max,
    }
    (OUT / "analysis_complete.json").write_text(json.dumps(write, indent=2))


if __name__ == "__main__":
    main()
