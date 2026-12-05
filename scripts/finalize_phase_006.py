"""Aggregate completed development evidence and create a sanitized review archive."""

# ruff: noqa: E501 -- scientific prose templates and complete report rows.
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lidar_debias.development.pipeline import stable_seed
from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_006"
REPORT = ROOT / "reports/phase_006"
CLASSES = ["standing", "walking", "sitting", "lying"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(name, value):
    (REPORT / name).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def table(name, rows):
    pd.DataFrame(rows).to_csv(REPORT / name, index=False, encoding="utf-8")


def document(name, text):
    (REPORT / name).write_text(text, encoding="utf-8")


def figures(condition_rows, runs, complexity):
    folder = REPORT / "figures"
    folder.mkdir(exist_ok=True)
    frame = pd.DataFrame(condition_rows)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    for ax, family in zip(
        axes.flat, ["pointnet", "pool", "gru", "grud", "quality", "trust"], strict=True
    ):
        for run in runs:
            if run["family"] != family or run["stage"] != "final":
                continue
            hist = read(OUT / "checkpoints" / run["name"] / "history.json")
            ax.plot([h["epoch"] for h in hist], [h["train_loss"] for h in hist], alpha=0.65)
            ax.plot(
                [h["epoch"] for h in hist],
                [h["validation_loss"] for h in hist],
                linestyle="--",
                alpha=0.65,
            )
        ax.set(title=family, xlabel="Epoch", ylabel="Cross entropy")
        ax.grid(alpha=0.2)
    fig.suptitle("Training solid / validation dashed;all three final seeds")
    fig.savefig(folder / "convergence.png", dpi=160)
    plt.close(fig)
    means = (
        frame.groupby(["model", "seed"])
        .macro_f1.mean()
        .groupby("model")
        .agg(["mean", "min", "max"])
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.barh(means.index, means["mean"])
    ax.errorbar(
        means["mean"],
        np.arange(len(means)),
        xerr=[means["mean"] - means["min"], means["max"] - means["mean"]],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    ax.set(
        xlabel="Validation take-equal Macro-F1;mean of seven conditions",
        xlim=(0, 1),
        title="Observed seed range,not a confidence interval",
    )
    fig.savefig(folder / "macro_f1_comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    order = sorted(frame.model.unique())
    x = np.arange(len(order))
    width = 0.25
    for j, (label, conditions) in enumerate(
        [
            ("clean", ["clean"]),
            ("independent10", ["A10", "B10", "C10"]),
            ("independent25", ["A25", "B25", "C25"]),
        ]
    ):
        values = [
            frame[(frame.model == family) & frame.condition.isin(conditions)].macro_f1.mean()
            for family in order
        ]
        ax.bar(x + (j - 1) * width, values, width, label=label)
    ax.set_xticks(x, order, rotation=25)
    ax.set(ylabel="Validation take-equal Macro-F1", ylim=(0, 1))
    ax.legend()
    fig.savefig(folder / "clean_corrupted.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, rate in zip(axes, [10, 25], strict=True):
        for arm in ["A", "B", "C"]:
            values = [
                frame[(frame.model == family) & (frame.condition == f"{arm}{rate}")].macro_f1.mean()
                for family in order
            ]
            ax.plot(order, values, marker="o", label=arm)
        ax.tick_params(axis="x", rotation=45)
        ax.set(title=f"Independent {rate}% loss", ylim=(0, 1), ylabel="Macro-F1")
        ax.legend()
    fig.savefig(folder / "arms_abc.png", dpi=160)
    plt.close(fig)
    perclass = pd.read_csv(REPORT / "PER_CLASS_RESULTS.csv")
    grid = (
        perclass.groupby(["model", "class"])
        .f1.mean()
        .unstack()
        .reindex(index=order, columns=CLASSES)
    )
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    im = ax.imshow(grid.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(len(order)), order)
    fig.colorbar(im, ax=ax, label="Mean validation F1")
    fig.savefig(folder / "per_class.png", dpi=160)
    plt.close(fig)
    neural = [
        r
        for r in complexity
        if r["model"] in {"pointnet", "pool", "gru", "grud", "quality", "trust"}
    ]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for row in neural:
        ax.scatter(row["parameters"], row["end_to_end_probe_windows_per_second"])
        ax.annotate(row["model"], (row["parameters"], row["end_to_end_probe_windows_per_second"]))
    ax.set(
        xscale="log",
        xlabel="Trainable parameters",
        ylabel="Complete-window training probe windows/s",
    )
    fig.savefig(folder / "computational_efficiency.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    for i, family in enumerate(order):
        vals = frame[frame.model == family].groupby("seed").macro_f1.mean()
        ax.scatter(np.repeat(i, len(vals)), vals)
    ax.set_xticks(range(len(order)), order, rotation=25)
    ax.set(
        ylabel="Validation Macro-F1 across seven conditions",
        ylim=(0, 1),
        title="Every final seed;no best-seed selection",
    )
    fig.savefig(folder / "seed_sensitivity.png", dpi=160)
    plt.close(fig)


def main():
    assert (OUT / "training_complete.json").exists(), (
        "Do not present an incomplete benchmark as complete"
    )
    runs = read(OUT / "run_registry.json")
    classical = read(OUT / "classical_results.json")
    probes = read(OUT / "throughput_benchmark.json")
    final = [r for r in runs if r["stage"] == "final"]
    assert len(runs) == 30 and len(final) == 18
    assert all(len([r for r in final if r["family"] == family]) == 3 for family in probes)
    baseline = read(OUT / "historical_baseline.json")
    changed = [p for p, h in baseline.items() if sha256_file(ROOT / p) != h]
    assert not changed, changed
    cache = [read(p) for p in sorted((OUT / "cache").glob("*/index.local.json"))]
    assert len(cache) == 103
    exposure = []
    condition_names = ["clean", "A10", "B10", "C10", "A25", "B25", "C25"]
    for run in runs:
        counts = np.zeros(7, dtype=int)
        for meta in cache:
            if meta["role"] != "train":
                continue
            for anchor in range(meta["anchors"]):
                base = stable_seed(6060000, meta["take"], anchor)
                for epoch in range(run["epochs"]):
                    counts[(base + epoch) % 7] += 1
        for condition, count in zip(condition_names, counts, strict=True):
            exposure.append(
                dict(
                    model=run["family"],
                    stage=run["stage"],
                    seed=run["seed"],
                    learning_rate=run["learning_rate"],
                    condition=condition,
                    effective_training_windows=int(count),
                )
            )
    table("EFFECTIVE_TRAINING_EXPOSURE.csv", exposure)
    for entry in cache:
        for name, h in entry["cache_sha256"].items():
            assert sha256_file(OUT / "cache" / entry["take"] / name) == h
    original_checks = []
    # Only the103 already-authorized development input paths are rehashed.
    for entry in cache:
        for name, h in entry["inputs_sha256"].items():
            assert sha256_file(ROOT / "data/raw/WorkLiDAR-201" / entry["take"] / name) == h
        original_checks.append(entry["take_index"])
    tests = []
    for args in [["-m", "pytest", "-q"], ["-m", "ruff", "check", "."]]:
        run = subprocess.run(
            [sys.executable, *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        tests.append("$ python " + " ".join(args) + "\n" + run.stdout + run.stderr)
        assert run.returncode == 0
    document("TEST_RESULTS.txt", "\n".join(tests))
    conditions = []
    per_class = []
    validation = []
    complexity = []
    resource = []
    paired = []
    confusions = []
    for run in final:
        family = run["family"]
        seed = run["seed"]
        best = run["best_metrics"]
        validation.append(
            dict(
                model=family,
                seed=seed,
                split="validation",
                macro_f1=run["best_validation_score"],
                loss=best["loss"],
                best_epoch=run["best_epoch"],
            )
        )
        validation.append(
            dict(
                model=family,
                seed=seed,
                split="training",
                macro_f1=run["full_training_metrics"]["score"],
                loss=run["full_training_metrics"]["loss"],
                best_epoch=run["best_epoch"],
            )
        )
        for condition, values in best["conditions"].items():
            conditions.append(
                dict(
                    model=family,
                    seed=seed,
                    condition=condition,
                    macro_f1=values["macro_f1"],
                    balanced_accuracy=values["balanced_accuracy"],
                    degradation_from_clean=best["conditions"]["clean"]["macro_f1"]
                    - values["macro_f1"],
                )
            )
            confusions.append(
                dict(
                    model=family,
                    seed=seed,
                    condition=condition,
                    confusion_take_equal=values["confusion"],
                )
            )
            for i, activity in enumerate(CLASSES):
                per_class.append(
                    dict(
                        model=family,
                        seed=seed,
                        condition=condition,
                        **{"class": activity},
                        precision=values["precision"][i],
                        recall=values["recall"][i],
                        f1=values["f1"][i],
                    )
                )
        resource.append(
            dict(
                model=family,
                seed=seed,
                training_validation_seconds=run["duration_seconds"],
                best_checkpoint_forward_ms_per_window=1000
                * best["inference_seconds"]
                / best["windows"],
                peak_gpu_allocated_bytes=run["peak_allocated_bytes"],
                peak_gpu_reserved_bytes=run["peak_reserved_bytes"],
            )
        )
        prediction = np.load(OUT / "checkpoints" / run["name"] / "validation_predictions.local.npz")
        for take in np.unique(prediction["takes"]):
            for condition in best["conditions"]:
                chosen = (prediction["takes"] == take) & (prediction["conditions"] == condition)
                y = prediction["targets"][chosen]
                p = prediction["probabilities"][chosen].argmax(1)
                paired.append(
                    dict(
                        model=family,
                        seed=seed,
                        take=take,
                        condition=condition,
                        activity=CLASSES[int(y[0])],
                        anchor_accuracy=float((y == p).mean()),
                        windows=len(y),
                    )
                )
    for record in classical["models"]:
        family = record["family"]
        seed = record["seed"]
        score = np.mean([v["macro_f1"] for v in record["conditions"].values()])
        validation.append(
            dict(
                model=family,
                seed=seed,
                split="validation",
                macro_f1=score,
                loss=record["validation_loss"],
                best_epoch=None,
            )
        )
        validation.append(
            dict(
                model=family,
                seed=seed,
                split="training",
                macro_f1=float(
                    np.mean([v["macro_f1"] for v in record["training_conditions"].values()])
                ),
                loss=record["training_loss"],
                best_epoch=None,
            )
        )
        for condition, values in record["conditions"].items():
            conditions.append(
                dict(
                    model=family,
                    seed=seed,
                    condition=condition,
                    macro_f1=values["macro_f1"],
                    balanced_accuracy=values["balanced_accuracy"],
                    degradation_from_clean=record["conditions"]["clean"]["macro_f1"]
                    - values["macro_f1"],
                )
            )
            confusions.append(
                dict(
                    model=family,
                    seed=seed,
                    condition=condition,
                    confusion_take_equal=values["confusion"],
                )
            )
            for i, activity in enumerate(CLASSES):
                per_class.append(
                    dict(
                        model=family,
                        seed=seed,
                        condition=condition,
                        **{"class": activity},
                        precision=values["precision"][i],
                        recall=values["recall"][i],
                        f1=values["f1"][i],
                    )
                )
        resource.append(
            dict(
                model=family,
                seed=seed,
                training_validation_seconds=record["duration_seconds"],
                best_checkpoint_forward_ms_per_window=1000
                * record["inference_seconds"]
                / sum(v["windows"] for v in record["conditions"].values()),
                peak_gpu_allocated_bytes=0,
                peak_gpu_reserved_bytes=0,
            )
        )
    for family, probe in probes.items():
        complexity.append(
            dict(
                model=family,
                parameters=probe["parameters"],
                end_to_end_probe_windows_per_second=probe["end_to_end_windows_per_second"],
                batch_size=probe["batch_size"],
                peak_probe_gpu_bytes=probe["peak_allocated_bytes"],
            )
        )
    complexity.extend(
        [
            dict(
                model=r["family"],
                parameters=r["parameters"],
                tree_nodes=r["tree_nodes"],
                seed=r["seed"],
            )
            for r in classical["models"]
        ]
    )
    table(
        "TRAINING_RUNS.csv",
        [
            {k: v for k, v in r.items() if k not in {"best_metrics", "full_training_metrics"}}
            for r in runs
        ]
        + classical["tuning_attempts"]
        + [
            dict(
                stage="final",
                completed=True,
                **{k: v for k, v in r.items() if k not in {"conditions", "training_conditions"}},
            )
            for r in classical["models"]
        ],
    )
    table("VALIDATION_METRICS.csv", validation)
    table("PER_CLASS_RESULTS.csv", per_class)
    table("CONDITION_COMPARISON.csv", conditions)
    table("MODEL_COMPLEXITY.csv", complexity)
    table("RESOURCE_USAGE.csv", resource)
    table(
        "SHORTCUT_DIAGNOSTICS.csv",
        [
            {k: v for k, v in d.items() if k not in {"precision", "recall", "f1", "confusion"}}
            for d in classical["diagnostics"]
        ],
    )
    write("CONFUSION_MATRICES.json", confusions)
    frame = pd.DataFrame(conditions)
    seed_summary = frame.groupby(["model", "seed"]).macro_f1.mean().reset_index()
    sensitivity = (
        seed_summary.groupby("model")
        .macro_f1.agg(["mean", "std", "min", "max", "count"])
        .reset_index()
    )
    sensitivity["std"] = sensitivity["std"].fillna(0)
    sensitivity.to_csv(REPORT / "SEED_SENSITIVITY.csv", index=False)
    private = pd.DataFrame(paired)
    private.to_csv(OUT / "per_take_results.local.csv", index=False)
    # Keep identities local;release paired effect distributions,not recording identifiers.
    trust = private[private.model == "trust"]
    paired_rows = []
    for comparator in ["grud", "quality", "pool", "gru", "pointnet"]:
        merged = trust.merge(
            private[private.model == comparator],
            on=["seed", "take", "condition", "activity"],
            suffixes=("_trust", "_baseline"),
        )
        merged["difference"] = merged.anchor_accuracy_trust - merged.anchor_accuracy_baseline
        merged.to_csv(OUT / f"paired_trust_{comparator}.local.csv", index=False)
        for (condition, activity), group in merged.groupby(["condition", "activity"]):
            paired_rows.append(
                dict(
                    comparison=f"trust_minus_{comparator}",
                    condition=condition,
                    activity=activity,
                    take_seed_pairs=len(group),
                    mean_take_accuracy_difference=group.difference.mean(),
                    median=group.difference.median(),
                    minimum=group.difference.min(),
                    maximum=group.difference.max(),
                    positive=int((group.difference > 0).sum()),
                    negative=int((group.difference < 0).sum()),
                    tied=int((group.difference == 0).sum()),
                )
            )
    table("PER_TAKE_AGGREGATES.csv", paired_rows)
    figures(conditions, runs, complexity)
    all_checks = [c for m in cache for c in m["checks"]]
    count_rows = []
    mask_rows = []
    missing_evidence = 0
    phase_offsets = []
    for meta in cache:
        present = np.load(OUT / "cache" / meta["take"] / "observation_mask.npy", mmap_mode="r")
        temporal = np.load(OUT / "cache" / meta["take"] / "temporal.npy", mmap_mode="r")
        observed_age = temporal[:, :, 4][present] * 2000
        remainder = np.mod(observed_age, 200)
        phase_offsets.extend(np.minimum(remainder, 200 - remainder).tolist())
        for i, a in enumerate(meta["audits"]):
            missing_evidence += int(a["slots"] - present[i].sum())
        for condition in meta["conditions"]:
            count_rows.append(
                dict(
                    role=meta["role"],
                    activity=meta["activity"],
                    condition=condition,
                    anchors=meta["anchors"],
                )
            )
        for check in meta["checks"]:
            mask_rows.append(
                dict(
                    role=meta["role"],
                    activity=meta["activity"],
                    target_rate=check["rate"],
                    realized_fraction=check["realized_fraction"],
                )
            )
    pd.DataFrame(count_rows).groupby(["role", "activity", "condition"]).anchors.agg(
        ["count", "sum", "min", "max"]
    ).reset_index().to_csv(REPORT / "SAMPLE_COUNTS.csv", index=False)
    pd.DataFrame(mask_rows).groupby(["role", "activity", "target_rate"]).realized_fraction.agg(
        ["count", "mean", "min", "max"]
    ).reset_index().to_csv(REPORT / "MASK_AGGREGATES.csv", index=False)
    audit = dict(
        takes=103,
        train_takes=72,
        validation_takes=31,
        training_anchors=sum(m["anchors"] for m in cache if m["role"] == "train"),
        validation_anchors=sum(m["anchors"] for m in cache if m["role"] == "validation"),
        unique_cached_windows=sum(len(m["windows"]) for m in cache),
        zero_controls=103,
        positive_reference_controls=sum(
            c["reference_compared"] and c["rate"] > 0 for c in all_checks
        ),
        compared_points=sum(c["compared_points"] for c in all_checks),
        ab_budgets_exact=True,
        zero_tensors_exact=True,
        difop_preserved=True,
        unavailable_windows=sum(a["unavailable"] for m in cache for a in m["audits"]),
        missing_evidence_slots=missing_evidence,
        missing_evidence_definition="Known event slots without valid points,including missing exports or emptied delivered clouds;not an independent participant count",
        sparse_observations=sum(a["sparse_observations"] for m in cache for a in m["audits"]),
        truncated_observations=sum(a["truncated"] for m in cache for a in m["audits"]),
        cache_bytes=sum(p.stat().st_size for p in (OUT / "cache").rglob("*") if p.is_file()),
        cache_seconds=sum(m["wall_seconds"] for m in cache),
        descriptor_seconds=sum(m["descriptor_seconds"] for m in cache),
        original_inputs_verified=len(original_checks),
        historical_files_verified=len(baseline),
        historical_changes=changed,
        sealed_roles=["calibration", "test", "purged"],
        roles=read(OUT / "training_complete.json")["roles"],
    )
    write("PIPELINE_EVIDENCE.json", audit)
    write(
        "TEMPORAL_PLACEHOLDER_AUDIT.json",
        dict(
            nominal_period_ms=200,
            source_export_min_interval_ms=195,
            observed_window_observation_count=len(phase_offsets),
            absolute_nominal_phase_offset_ms=dict(
                mean=float(np.mean(phase_offsets)),
                median=float(np.median(phase_offsets)),
                maximum=float(np.max(phase_offsets)),
            ),
            near_bin_boundary_observations=int(np.sum(np.array(phase_offsets) >= 90)),
            interpretation="Nominal200ms schedule proxy,not ground-truth missing packet labels. Delivery phase may differ from recording-start phase. Counts include overlapping-window repetitions. Missing evidence includes placeholders or emptied deliveries;empty-window counts are exact. No clean schedule is exposed to native C.",
        ),
    )
    # Classification of observed development directions only,no practical/significance margin.
    pivot = frame.pivot(index=["seed", "condition"], columns="model", values="macro_f1")
    differences = [
        pivot.loc[(s, c), "trust"] - pivot.loc[(s, c), b]
        for s in [6061001, 6061002, 6061003]
        for c in ["clean", "A10", "B10", "C10", "A25", "B25", "C25"]
        for b in ["grud", "quality"]
    ]
    if all(x > 0 for x in differences):
        characterization = "Consistent improvement observed."
    elif all(x < 0 for x in differences):
        characterization = "Inferior performance."
    elif np.mean(differences) > 0:
        characterization = "Mixed or condition-dependent improvement."
    else:
        characterization = "No clear improvement."
    decision = "READY_FOR_ABLATION_AND_CALIBRATION_REVIEW"
    write(
        "ACCEPTANCE.json",
        dict(
            outcome=decision,
            development_evidence=characterization,
            completed_neural_runs=len(runs),
            completed_final_neural_runs=18,
            completed_final_rf_seeds=3,
            final_test_accessed=False,
            calibration_accessed=False,
            phase_007_authorized=False,
            statistical_superiority_claim=False,
            methodological_originality_claim=False,
        ),
    )
    means = sensitivity.set_index("model")["mean"].to_dict()
    condition_means = frame.groupby(["model", "condition"]).macro_f1.mean().unstack()
    quality_deltas = (condition_means.loc["trust"] - condition_means.loc["quality"]).to_dict()
    grud_deltas = (condition_means.loc["trust"] - condition_means.loc["grud"]).to_dict()
    lying = (
        pd.DataFrame(per_class).query("`class` == 'lying'").groupby("model").recall.mean().to_dict()
    )
    strongest = max(classical["diagnostics"], key=lambda d: d["macro_f1"])
    mechanism = dict(
        trust_minus_quality_by_condition=quality_deltas,
        trust_minus_grud_by_condition=grud_deltas,
        mean_lying_recall=lying,
        strongest_isolated_diagnostic=dict(
            name=strongest["diagnostic"], macro_f1=strongest["macro_f1"]
        ),
        first_ablation_priority="Separate hidden decay and age penalty:their benefit is unestablished or mixed in these development directions"
        if np.mean(list(quality_deltas.values())) <= 0
        else "Separate hidden decay and age penalty to test which explains the observed positive development difference",
        additional_plan=[
            "Remove spatial descriptors with matched capacity and information controls",
            "Remove temporal descriptors while retaining causal masks",
            "Audit count/position/acquisition confounding against the strongest diagnostic",
            "Preserve all three seeds and paired masks;analyze lying recall and unavailable windows",
        ],
        execution_status="PLAN_ONLY_REQUIRES_SCIENTIFIC_APPROVAL",
        interpretation="Descriptive dependent development observations;no causal mechanism or originality claim",
    )
    write("MECHANISM_FINDINGS.json", mechanism)
    document(
        "ABLATION_PLAN.md",
        "# Development-grounded subsequent ablation plan\n\n"
        + json.dumps(mechanism, indent=2)
        + "\n",
    )
    rows = "\n".join(
        f"| {model} | {value:.4f} |" for model, value in sorted(means.items(), key=lambda r: -r[1])
    )
    protocol = """# Prespecified development protocol

Use every eligible anchor from72 training/31 validation takes;recording end is the original session endedAt,independent of corruption. H2s,prefix3s,stride1s,N<=1024,T<=32. Seven UNIQUE conditions:clean,A10,B10,C10,A25,B25,C25. Identical clean A/B/C tensors are checked but stored once. Fixed one MSOP mask per take/rate;training and validation seeds are disjoint. Common point-sampling seeds across arms. A/B use explicitly counterfactual clean boundaries and window-conditioned age-eligible matched deletion. C uses only retained packet grouping/times. Only host receipt timestamps are available;not physical laser times.

Neural selection:AdamW,LR candidates0.0003/0.001,tuning seed6061000,max7 epochs each,patience5. Select by equally averaged seven-condition validation take-equal Macro-F1;ties lower LR then earliest epoch. Retrain chosen LR from scratch with6061001/2/3,max14 epochs,patience5;retain every seed and earliest best checkpoint. These bounded7/14-epoch development budgets were fixed before inspecting validation recognition results,below the suggested ceiling50;no optimal-convergence claim follows. Every epoch visits every training anchor once,cycling uniformly over seven conditions across epochs. Equal-class/equal-take/equal-anchor loss weights prevent recording duration domination. All neural families have identical selection budgets and exposure policies. RF uses200 trees and min_leaf1/3 at the tuning seed,then the same three final seeds. Class prior is deterministic,not three independent fits. No temperature,selective threshold,risk calibration,burst or50% condition is used.

GPU batch size is selected only by finite synthetic/update and memory feasibility,with8/16/32 candidates and100-step complete-window training probes. This is resource engineering,not validation-outcome tuning. Checkpoints include optimizer and CPU/CUDA RNG state for epoch-boundary resume. Final evaluations include all validation anchors and all seven conditions;unavailable windows remain in denominators. All reported comparisons are development evidence. No independence of windows,takes or nominal acquisition blocks is assumed.
"""
    baseline_doc = """# Baseline implementations and provenance

Class prior fits the balanced training target distribution;ties use deterministic argmax. Random Forest uses59 geometric/temporal statistics from the same centered sampled points,observable evidence and availability;200 trees,min_leaf1/3,weighted training only. It has no neural parameter count;tree nodes are reported. Classical fits have no epoch convergence curves;their fitted losses/timings and every tuning candidate are recorded.

The PointNet-style implementation retains learned XYZ3x3 and64-feature transforms,shared64/128/1024 point layers,symmetric max pooling,512/256 classification layers and FC BatchNorm. Adaptations are XYZI,four classes,validity-aware point BatchNorm,a singleton FC-BatchNorm fallback,masked temporal mean,and full-scene causal windows. It is NOT an exact reproduction. Architecture reference:[original classification code](https://raw.githubusercontent.com/charlesq34/pointnet/master/models/pointnet_cls.py) and[transform networks](https://raw.githubusercontent.com/charlesq34/pointnet/master/models/transform_nets.py). No external code is executed and no pretrained weights are used. Feature-transform orthogonality regularization is included.

Pool/GRU share the validated compact point encoder. The strong GRU-D adaptation uses whole-cloud masks,irregular retained receipt intervals,learned input/hidden decays,concatenated missingness and a current-encoder clean-training embedding mean recomputed before every epoch. Positive initial input decay avoids zero-ReLU dead initialization. Means remain fixed within an epoch and validation never updates them. This adaptation follows the time/missingness/mean-decay principles of[GRU-D](https://pmc.ncbi.nlm.nih.gov/articles/PMC5904216/);it is not an exact clinical implementation.

Quality-aware aggregation has the same encoder,GRU,time embedding and14-dimensional quality input as Trust,with attention but without explicit hidden-state decay or learned age penalty. Its capacity differs from Trust by129 parameters(<0.1%),providing a matched information/capacity comparator. Trust retains175815 parameters. All networks are initialized from scratch. Encoder training remains end-to-end;no learned embeddings are cached for recognition.
"""
    documents = {
        "TRAINING_PROTOCOL.md": protocol,
        "BASELINE_IMPLEMENTATION.md": baseline_doc,
        "GOVERNANCE_CHECKPOINT.md": "# Governance\n\nCONFIRMED_BY_PROJECT_LEADER remains established for internal research across201 recordings,applicable consent/institutional/internal software use. The new explicit Phase006 authorization permits72 train/31 validation development operations. No prior permission is reopened,no new consent/ethics certificate/licence is invented. Calibration,test,purged remain sealed. No publication,redistribution or Phase007.\n",
        "PARTITION_INTEGRITY.md": "# Partition integrity\n\nThe original hashed acquisition-block embargo assignment remains72/31/33/32/33. Six exploratory takes remain train/purged. Metadata and derived windows inherit take roles. New independent development guard denies98 sealed take paths and refuses validation parameter updates. Historical Phase005 guard is unchanged. See PIPELINE_EVIDENCE.json and training gate hashes. Nominal blocks are not independently verified acquisition sessions.\n",
        "PIPELINE_VALIDATION.md": "# Pipeline validation\n\nAll103 clean development takes were checked against pinned JavaScript reference points,seven ownership fields,callback eligibility and callback timestamps. Representatives were lexicographically first per role/class,chosen before recognition results;both10%/25% direct comparisons were required for these eight takes. All103 zero-loss tensor controls and A/B age-eligible budget controls passed. DIFOP remains intact. All decision anchors use corruption-independent session start/end. Cache float32 inputs are checked after serialization;dynamic batch trimming removes only padded slots. No original PCD file is opened or new PCD-equivalence claim made. Missing-grid placeholders are separated from delivered callbacks;source5Hz export tolerance195ms is preserved. Callback host timestamps,prefix-max availability,point receipt times and decision anchors remain distinct. Temporal descriptors use only information available by the anchor,including whole-window missingness;they are not claimed to be online per-event predictions before the anchor.\n",
        "TRAINING_RESULTS.md": "# Completed runs\n\nSee TRAINING_RUNS.csv,VALIDATION_METRICS.csv,CONDITION_COMPARISON.csv,PER_CLASS_RESULTS.csv,CONFUSION_MATRICES.json and all final-seed figures. Every neural LR candidate and final seed is retained. Training loss curves are weighted stochastic-condition objectives;full training metrics at the selected checkpoint use all seven conditions. Validation loss is take-equal over all conditions. RF/class-prior are one-shot classical fits and have no epoch curves.\n",
        "DEVELOPMENT_COMPARISON.md": "# Development comparison\n\nMean validation Macro-F1 over seven conditions and all final seeds:\n\n| Model | Macro-F1 |\n|---|---:|\n"
        + rows
        + "\n\nThese are development outcomes used for selection,not independent-test estimates. No participant,room or population generalization or statistical superiority is established.\n",
        "MODEL_SELECTION.md": "# Model selection\n\nLR selection follows the frozen two-candidate tuning policy at one designated tuning seed. Three new final seeds are all reported and preserved;none is chosen as the scientific winner. Each has an earliest best validation checkpoint,with hashes retained locally. Calibration observations and thresholds remain untouched. Validation performance is development evidence with selection optimism. The next review must decide on ablations and whether calibration may begin;this report grants neither operation automatically.\n",
        "SHORTCUT_ANALYSIS.md": "# Shortcut analysis\n\nSix isolated RF diagnostics examine observable point counts,availability,spatial evidence,temporal evidence,absolute position(clean only),and acquisition-order/date metadata(clean only). These diagnostic fields are never concatenated into ordinary recognition features. Their development outcomes are in SHORTCUT_DIAGNOSTICS.csv. Naturally sparse lying observations are retained,never called falls;lying recall is reported per model/condition/seed. Full-scene sparsity does not establish independent person geometry. Compare Trust to matched-capacity/information quality attention and GRU-D before attributing any difference to decay or evidence mechanisms. Subsequent ablations should separately remove spatial descriptors,temporal descriptors,hidden decay,and age penalty,and include matched information/capacity controls with identical seed/mask exposure. No ablation is executed in this phase.\n",
        "COMPUTATIONAL_FEASIBILITY.md": "# Measured computational feasibility\n\nThe100-step probes include complete-window memory mapping,collation,host/device transfer,forward/backward and finite-gradient checks;batch size is chosen without validation outcomes. Probe weights are discarded. RESOURCE_USAGE.csv and throughput_benchmark evidence distinguish training+validation wall time,batch forward latency,allocator peaks,and CPU/GPU telemetry. GPU temperature,clock,power and board memory are sampled;allocator memory is not total board occupancy. CPU process accounting uses the actual process pseudo-handle;disk free space is sampled. Cached inputs/provenance replace per-epoch PCAP replay. No learned embeddings are cached for end-to-end training. Actual run durations supersede the earlier135-hour scenario,which was an estimate for a different experimental schedule.\n",
        "SCIENTIFIC_DECISION.md": f"# Scientific decision\n\nOperational outcome:{decision}.\n\nDevelopment evidence:{characterization}\n\nThis describes observed development directions,without a practical margin,independence assumption or significance/equivalence guarantee. Negative results are valid. The primary contribution remains controlled packet-aware robustness measurement;no methodological originality follows from development training. Calibration,final testing,publication,redistribution and Phase007 require separate scientific approval.\n",
        "LIMITATIONS.md": "# Limitations\n\nOne annotated participant/room,limited dependent acquisition runs and one nominal held-out block per class restrict all interpretation to the observed context. Validation informs tuning and checkpoint selection and is not an independent final test. Three final initializations do not create independent participants. One mask per take/rate does not establish corruption-seed robustness. Bounded7/14 epoch schedules are not proof of convergence or optimal hyperparameters. PointNet/GRU-D adaptations are documented,not exact canonical reproductions. A/B clean-boundary/age-matched controls are counterfactual;native inference uses C only. Host receipt times are not laser firing ground truth. No original PCD validation is extended. Descriptor proxies are sampled-cloud features,not verified person/tracker ground truth. Fully unavailable windows keep prior predictions and stay in denominators. No selective-risk guarantee,calibration or final-test estimate is available.\n",
        "HANDOFF.md": "# Handoff\n\nStop after Phase006. Preserve all candidate checkpoints and three final seeds locally. Submit the sanitized archive for scientific review of actual development findings and the bounded ablation plan. Do not fit thresholds/temperature,risk calibration,open final-test data,generate burst/50% corruptions,publish,redistribute or execute Phase007 without explicit scientific approval. Reproduce training with the frozen source/config hashes and epoch-boundary optimizer/RNG checkpoints.\n",
    }
    report = f"""# Phase006 — Entraînement de développement et comparaison

Décision opérationnelle : **{decision}**.

Évidence de développement pour LiDAR-Trust : **{characterization}**.

Les72 prises d'entraînement et31 de validation ont été utilisées avec toutes leurs décisions éligibles :{audit["training_anchors"]} et{audit["validation_anchors"]} ancres respectivement. Les33 prises de calibration,32 de test et33 exclues sont restées inaccessibles. L'autorisation demeure CONFIRMED_BY_PROJECT_LEADER ;aucune question de gouvernance résolue n'a été rouverte.

Les103 contrôles propres et{audit["positive_reference_controls"]} comparaisons positives prédéfinies couvrent{audit["compared_points"]:,} points de référence. Égalité XYZI,provenance,horodatages,tenseurs sans perte et budgets A/B ont été vérifiés. Les PCD originaux n'ont pas été ouverts. Les fenêtres manquantes/vides restent au dénominateur :{audit["unavailable_windows"]} fenêtres entièrement indisponibles ;{audit["truncated_observations"]} observations tronquées.

Les six familles neuronales ont chacune deux essais de taux d'apprentissage et trois entraînements finaux indépendants,dans un budget commun fixé avant validation. La forêt aléatoire a trois graines finales ;le prior est déterministe. Aucun meilleur tirage aléatoire n'est sélectionné pour le compte rendu. Le candidat Trust conserve175815 paramètres. Les checkpoints,normalisations,prédictions par prise et caches restent locaux.

| Modèle | Macro-F1 de validation,moyenne des sept conditions et graines finales |
|---|---:|
{rows}

Ces résultats sont des observations de développement. Ils ne démontrent ni supériorité statistique,ni originalité méthodologique,ni généralisation aux personnes ou salles. Les diagnostics de raccourcis sont isolés des entrées ordinaires ;les observations lying restent distinctes d'une chute. Les courbes,matrices de confusion,détails par classe/condition/graines et coûts mesurés sont joints.

Les{len(baseline)} fichiers historiques contrôlés sont inchangés. Les103 entrées brutes de développement ont été revérifiées. Les tests complets et Ruff passent. Le budget de7 époques de sélection/14 époques finales est borné et commun ;il ne prouve pas la convergence optimale. Les durées mesurées remplacent les estimations de scénario pour ce programme précis.

Arrêt après006. Aucune calibration,test final,publication,redistribution ou phase007 n'est exécutée ou autorisée par cette décision.
"""
    documents["REPORT.md"] = report
    documents["EXECUTIVE_SUMMARY.md"] = report
    for name, text in documents.items():
        document(name, text)
    gate = read(OUT / "training_gate.json")
    normalizer = read(OUT / "normalizer.local.json")
    write(
        "NORMALIZATION_PARAMETERS.json",
        {key: value for key, value in normalizer.items() if key != "fit_take_indexes"},
    )
    write(
        "RUN_PROVENANCE.json",
        dict(
            time_utc=datetime.now(UTC).isoformat(),
            training_gate=gate,
            resource_benchmark_source_sha256=read(OUT / "resource_benchmark_gate.json")["source"][
                "source_snapshot_sha256"
            ],
            resource_benchmark_note=read(OUT / "resource_benchmark_gate.json")["note"],
            cache_gate_sha256=sha256_file(OUT / "cache_gate.local.json"),
            partition_sha256=read(OUT / "cache_gate.local.json")["partition_sha256"],
            checkpoint_hashes=[
                dict(model=r["family"], seed=r["seed"], sha256=r["checkpoint_sha256"])
                for r in final
            ],
            mask_hash_manifest_sha256=hashlib.sha256(
                json.dumps([[c["mask_sha256"] for c in m["checks"]] for m in cache]).encode()
            ).hexdigest(),
            preserved_history_files=len(baseline),
            original_input_hashes_local=True,
            private_evidence_excluded=True,
        ),
    )
    write("RESOURCE_PROBES.json", probes)
    # Explicit review allowlist:no observations,checkpoints or private recording identifiers.
    common = [
        ROOT / "configs/phase_006.yaml",
        ROOT / "scripts/run_phase_006.py",
        ROOT / "scripts/benchmark_phase_006.py",
        ROOT / "scripts/cache_phase_006.py",
        ROOT / "scripts/prepare_phase_006.py",
        Path(__file__).resolve(),
        ROOT / "scripts/native_loss_replay.cjs",
        ROOT / "scripts/finalize_phase_003a.py",
        ROOT / "pyproject.toml",
        ROOT / "AGENTS.md",
        ROOT / "docs/decisions/PHASE_006_AUTHORIZATION.md",
    ]
    common += list((ROOT / "src/lidar_debias").rglob("*.py")) + list((ROOT / "tests").glob("*.py"))
    manifest = REPORT / "FILE_MANIFEST_SHA256.txt"
    files = sorted(set(common + [p for p in REPORT.rglob("*") if p.is_file() and p != manifest]))
    entries = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files}
    manifest.write_text(
        "".join(f"{h}  {p}\n" for p, h in sorted(entries.items())), encoding="utf-8"
    )
    archive = ROOT / "artifacts/phase_006_review.zip"
    assert not archive.exists(), "Preserve existing archives;use a revision"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for path in [*files, manifest]:
            z.write(path, path.relative_to(ROOT).as_posix())
    digest = sha256_file(archive)
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(p)).hexdigest() == h for p, h in entries.items())
        assert z.read("reports/phase_006/REPORT.md") == (REPORT / "REPORT.md").read_bytes()
    verification = dict(
        sha256=digest,
        entries=len(entries) + 1,
        verified_internal_hashes=len(entries),
        crc_errors=0,
        report_identical=True,
    )
    (OUT / "archive_verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            dict(outcome=decision, evidence=characterization, means=means, archive=verification),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
