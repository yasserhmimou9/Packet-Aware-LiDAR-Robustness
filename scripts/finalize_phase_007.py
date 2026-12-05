"""Aggregate actual development evidence and create a sanitized review archive."""

import csv
import json
import platform
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from analyze_phase_007 import analyze

from lidar_debias.reproducibility import sha256_file
from lidar_debias.training.models import PointNetStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_007"
REPORT = ROOT / "reports/phase_007"


def read(path):
    return json.loads(path.read_text())


def write(name, value):
    (REPORT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def doc(name, value):
    (REPORT / name).write_text(value.strip() + "\n", encoding="utf-8")


def table(name, rows):
    assert rows, name
    with (REPORT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    selection = analyze()
    assert not selection["stage_b_trigger"], "Stage B must be completed before finalization"
    config = yaml.safe_load((ROOT / "configs/phase_007.yaml").read_text())
    families, conditions = config["candidates"], config["conditions"]
    selected = selection["selected"]
    decision = "BENCHMARK_FIRST_RECOMMENDED"
    historical = read(OUT / "historical_integrity.local.json")
    for path, expected in historical.items():
        assert sha256_file(ROOT / path) == expected, path
    parity = [read(OUT / "embeddings" / str(seed) / "complete.json") for seed in config["seeds"]]
    assert all(r["max_logit_error"] == r["max_stored_probability_error"] == 0 for r in parity)
    diagnostics = read(OUT / "diagnostics.local.json")
    diagnostics["selected_P1"] = read(OUT / "selected_shortcuts.local.json")["results"]
    latency = read(OUT / "latency.json")
    backbone = PointNetStyle()
    backbone_parameters = sum(p.numel() for p in backbone.parameters()) - sum(
        p.numel() for p in backbone.head.parameters()
    )
    runs, classes, comparison, condrows, paired = [], [], [], [], []
    confusion = []
    complexity, seeds, curves = [], [], []
    for family in families:
        for lr in config["learning_rates"]:
            for seed in config["seeds"]:
                folder = OUT / "runs" / f"{family}_s{seed}_lr{lr:g}"
                run = read(folder / "complete.json")
                history = read(folder / "history.json")
                runs.append(
                    {
                        k: run[k]
                        for k in [
                            "family",
                            "seed",
                            "learning_rate",
                            "epochs",
                            "best_epoch",
                            "score",
                            "parameters",
                            "peak_allocated_bytes",
                            "peak_reserved_bytes",
                        ]
                    }
                    | {
                        "duration_epoch_seconds": sum(h["seconds"] for h in history),
                        "selected_lr": lr == selected[family]["lr"],
                        "checkpoint_sha256": sha256_file(folder / "best.pt"),
                    }
                )
                for h in history:
                    curves.append({"family": family, "seed": seed, "lr": lr, **h})
        picked = selected[family]
        scores = [r["score"] for r in picked["runs"]]
        comparison.append(
            {
                "model": family,
                "stage": "A_frozen_backbone",
                "mean_macro_f1": np.mean(scores),
                "seed_sd": np.std(scores, ddof=1),
                "minimum_seed": min(scores),
                "maximum_seed": max(scores),
                "learning_rate": picked["lr"],
            }
        )
        for run, base in zip(picked["runs"], selected["P0"]["runs"], strict=True):
            seed = run["seed"]
            seeds.append(
                {
                    "model": family,
                    "seed": seed,
                    "macro_f1": run["score"],
                    "difference_vs_P0": run["score"] - base["score"],
                }
            )
            clean = run["metrics"]["conditions"]["clean"]["macro_f1"]
            for condition, result in run["metrics"]["conditions"].items():
                for true_class, row in enumerate(result["confusion"]):
                    for predicted_class, count in enumerate(row):
                        confusion.append(
                            {
                                "model": family,
                                "seed": seed,
                                "condition": condition,
                                "true_class": true_class,
                                "predicted_class": predicted_class,
                                "take_equal_count": count,
                            }
                        )
                condrows.append(
                    {
                        "model": family,
                        "seed": seed,
                        "condition": condition,
                        "macro_f1": result["macro_f1"],
                        "balanced_accuracy": result["balanced_accuracy"],
                        "degradation_from_clean": clean - result["macro_f1"],
                        "standing_recall": result["recall"][0],
                        "walking_recall": result["recall"][1],
                        "takes": result["takes"],
                        "windows": result["windows"],
                    }
                )
                paired.append(
                    {
                        "model": family,
                        "seed": seed,
                        "condition": condition,
                        "macro_f1_difference_vs_P0": result["macro_f1"]
                        - base["metrics"]["conditions"][condition]["macro_f1"],
                    }
                )
                for i, name in enumerate(["standing", "walking", "sitting", "lying"]):
                    classes.append(
                        {
                            "model": family,
                            "seed": seed,
                            "condition": condition,
                            "class": name,
                            "precision": result["precision"][i],
                            "recall": result["recall"][i],
                            "f1": result["f1"][i],
                        }
                    )
            complexity.append(
                {
                    "model": family,
                    "seed": seed,
                    "trainable_parameters": run["parameters"],
                    "frozen_backbone_parameters": backbone_parameters,
                    "full_validation_seconds_including_metrics": run["metrics"]["seconds"],
                    "validation_windows": 6076,
                    "peak_allocated_bytes_including_embedding_cache": run["peak_allocated_bytes"],
                    "peak_reserved_bytes": run["peak_reserved_bytes"],
                    "head_only_amortized_gpu_ms_per_window": next(
                        r["median_amortized_window_gpu_ms"]
                        for r in latency["records"]
                        if r["model"] == family and r["seed"] == seed
                    ),
                }
            )
    table("TRAINING_RUNS.csv", runs)
    table("TRAINING_CURVES.csv", curves)
    table("ABLATION_RESULTS.csv", comparison)
    # Historical external reference: unchanged predictions, not retrained P0.
    original = []
    for seed in config["seeds"]:
        path = ROOT / f"outputs/phase_006/checkpoints/pointnet_final_s{seed}_lr0.0003/best.pt"
        original.append(sha256_file(path))
    comparison.append(
        {
            "model": "PointNet_original_006",
            "stage": "historical_end_to_end",
            "mean_macro_f1": 0.7424103603879114,
            "seed_sd": float(
                np.std([0.7057483186405821, 0.7350933264361972, 0.7863894360869551], ddof=1)
            ),
            "minimum_seed": 0.7057483186405821,
            "maximum_seed": 0.7863894360869551,
            "learning_rate": 0.0003,
        }
    )
    registry = read(ROOT / "outputs/phase_006/run_registry.json")
    for family in ["pool", "gru", "grud", "quality", "trust"]:
        old = [r for r in registry if r["family"] == family and r["stage"] == "final"]
        values = [r["best_validation_score"] for r in old]
        comparison.append(
            {
                "model": family + "_original_006",
                "stage": "historical_end_to_end",
                "mean_macro_f1": float(np.mean(values)),
                "seed_sd": float(np.std(values, ddof=1)),
                "minimum_seed": min(values),
                "maximum_seed": max(values),
                "learning_rate": old[0]["learning_rate"],
            }
        )
    classical = read(ROOT / "outputs/phase_006/classical_results.json")
    for family in ["random_forest", "prior"]:
        old = [r for r in classical["models"] if r["family"] == family]
        values = [float(np.mean([m["macro_f1"] for m in r["conditions"].values()])) for r in old]
        comparison.append(
            {
                "model": family + "_original_006",
                "stage": "historical_classical",
                "mean_macro_f1": float(np.mean(values)),
                "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "minimum_seed": min(values),
                "maximum_seed": max(values),
                "learning_rate": "not_applicable",
            }
        )
    table("MODEL_COMPARISON.csv", comparison)
    table("CONDITION_COMPARISON.csv", condrows)
    table("PER_CLASS_RESULTS.csv", classes)
    table("PAIRED_EFFECTS.csv", paired)
    table("SEED_SENSITIVITY.csv", seeds)
    aggregate = []
    for family in families:
        subset = [r for r in condrows if r["model"] == family]
        aggregate.append(
            {
                "model": family,
                "mean_macro_f1": float(np.mean([r["macro_f1"] for r in subset])),
                "mean_balanced_accuracy": float(np.mean([r["balanced_accuracy"] for r in subset])),
                "standing_recall": float(np.mean([r["standing_recall"] for r in subset])),
                "walking_recall": float(np.mean([r["walking_recall"] for r in subset])),
                "clean_macro_f1": float(
                    np.mean([r["macro_f1"] for r in subset if r["condition"] == "clean"])
                ),
                "native_C_macro_f1": float(
                    np.mean([r["macro_f1"] for r in subset if r["condition"] in {"C10", "C25"}])
                ),
            }
        )
    table("AGGREGATE_METRICS.csv", aggregate)
    table("MODEL_COMPLEXITY.csv", complexity)
    table("INFERENCE_LATENCY.csv", latency["records"])
    diagrows = []
    for category in ["v1", "shortcuts", "selected_P1"]:
        for row in diagnostics[category]:
            for condition, value in row["conditions"].items():
                for true_class, line in enumerate(value["confusion"]):
                    for predicted_class, count in enumerate(line):
                        confusion.append(
                            {
                                "model": category + "_" + row["intervention"],
                                "seed": row["seed"],
                                "condition": condition,
                                "true_class": true_class,
                                "predicted_class": predicted_class,
                                "take_equal_count": count,
                            }
                        )
                diagrows.append(
                    {
                        "category": category,
                        "intervention": row["intervention"],
                        "seed": row["seed"],
                        "condition": condition,
                        "macro_f1": value["macro_f1"],
                        "balanced_accuracy": value["balanced_accuracy"],
                        "standing_recall": value["recall"][0],
                        "walking_recall": value["recall"][1],
                        "retained_fraction": row.get("retained_fraction", ""),
                    }
                )
    table("SHORTCUT_DIAGNOSTICS.csv", diagrows)
    secondary = []
    for category in ["v1", "shortcuts", "selected_P1"]:
        names = list(dict.fromkeys(r["intervention"] for r in diagnostics[category]))
        for name in names:
            values = [
                m["macro_f1"]
                for r in diagnostics[category]
                if r["intervention"] == name
                for m in r["conditions"].values()
            ]
            secondary.append(
                {
                    "category": category,
                    "intervention": name,
                    "mean_macro_f1": float(np.mean(values)),
                }
            )
    table("DIAGNOSTIC_AGGREGATES.csv", secondary)
    observed = "\n".join(
        f"- {r['category']}/{r['intervention']}: {r['mean_macro_f1']:.6f}." for r in secondary
    )
    retained_fraction = float(
        np.mean(
            [
                r["retained_fraction"]
                for r in diagnostics["shortcuts"]
                if r["intervention"] == "background_proxy_only"
            ]
        )
    )
    table("CONFUSION_MATRICES.csv", confusion)
    p5 = read(OUT / "p5_interventions.json")["results"]
    secondary_conditions, secondary_classes = [], []
    interventions = [
        (category, row)
        for category in ["v1", "shortcuts", "selected_P1"]
        for row in diagnostics[category]
    ]
    interventions += [("P5_temporal", row) for row in p5]
    for category, row in interventions:
        clean_score = row["conditions"]["clean"]["macro_f1"]
        for condition, value in row["conditions"].items():
            secondary_conditions.append(
                {
                    "category": category,
                    "intervention": row["intervention"],
                    "seed": row["seed"],
                    "condition": condition,
                    "macro_f1": value["macro_f1"],
                    "balanced_accuracy": value["balanced_accuracy"],
                    "degradation_from_clean": clean_score - value["macro_f1"],
                    "takes": value["takes"],
                    "windows": value["windows"],
                }
            )
            for i, name in enumerate(["standing", "walking", "sitting", "lying"]):
                secondary_classes.append(
                    {
                        "category": category,
                        "intervention": row["intervention"],
                        "seed": row["seed"],
                        "condition": condition,
                        "class": name,
                        "precision": value["precision"][i],
                        "recall": value["recall"][i],
                        "f1": value["f1"][i],
                    }
                )
    table("SECONDARY_CONDITION_RESULTS.csv", secondary_conditions)
    table("SECONDARY_PER_CLASS_RESULTS.csv", secondary_classes)
    table(
        "P5_TEMPORAL_INTERVENTIONS.csv",
        [
            {
                key: row[key]
                for key in [
                    "seed",
                    "intervention",
                    "score",
                    "gate",
                    "elapsed_coefficient",
                    "age_coefficient",
                ]
            }
            for row in p5
        ],
    )
    write(
        "RESOURCE_USAGE.json",
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "stage_a_runs": len(runs),
            "epoch_train_validation_seconds": sum(r["duration_epoch_seconds"] for r in runs),
            "max_allocated_bytes": max(r["peak_allocated_bytes"] for r in runs),
            "max_reserved_bytes": max(r["peak_reserved_bytes"] for r in runs),
            "diagnostic_seconds": diagnostics["seconds"],
            "diagnostic_timing_scope": "V1 and original PointNet only; P1 not timed separately",
            "free_disk_bytes": shutil.disk_usage(ROOT).free,
            "allocator": "garbage_collection_threshold:0.6,max_split_size_mb:128",
            "latency_scope": (
                "frozen aggregator validation plus CPU metrics; excludes backbone extraction"
            ),
            "batchnorm": "head physical64; frozen backbone eval; no accumulation StageA",
            "warmed_gpu_inference": latency,
            "backbone_extraction_seconds": max(r["elapsed_seconds_total"] for r in parity),
            "cpu_peak_training": "not sampled; measurement-process peak available separately",
            "secondary_intervention_latency": (
                "not separately benchmarked; same fitted architectures"
            ),
        },
    )
    provenance = {
        "protocol": read(OUT / "protocol_lock.json"),
        "training_source": read(OUT / "training_source_lock.json"),
        "cache_integrity": read(OUT / "cache_integrity.json"),
        "access": read(OUT / "access_audit.json"),
        "historical_files_verified_unchanged": len(historical),
        "prior_phase_006_archive_sha256": sha256_file(ROOT / "artifacts/phase_006_review.zip"),
        "original_pointnet_checkpoint_sha256": original,
        "seeds": config["seeds"],
        "conditions": conditions,
        "parity": parity,
        "embeddings_sha256": {
            f"{seed}/{role}": sha256_file(OUT / "embeddings" / str(seed) / f"{role}_h.npy")
            for seed in config["seeds"]
            for role in ["train", "validation"]
        },
    }
    write("RUN_PROVENANCE.json", provenance)
    write(
        "ACCEPTANCE.json",
        {
            "scientific_decision": decision,
            "development_only": True,
            "stage_a_completed_runs": len(runs),
            "stage_b_executed": False,
            "stage_b_trigger": selection["stage_b_trigger"],
            "calibration_test_purged_opened": False,
            "historical_integrity_passed": True,
            "backbone_exact_parity": True,
            "novelty_established": False,
            "phase_008_authorized": False,
        },
    )
    doc(
        "BACKBONE_PARITY_VALIDATION.md",
        f"""# Numerical parity

All three inherited state dictionaries load strictly. Exact old/new logits on
{sum(p["windows"] for p in parity)} windows ({sum(p["batches"] for p in parity)} batches):
all6076 validation windows plus first32 training windows per seed. Maximum logit
error0. All18228 validation probability vectors exactly equal saved Phase006 outputs.
Remaining training embeddings were extracted with the same refactor but not all
recomputed twice. This is explicitly bounded validation,not a universal proof.
AMP BF16 inference,batch32,frozen eval BatchNorm; caches storedfloat32 without
additional quantization. Per-seed checkpoint and cache hashes are in provenance.
""",
    )
    ranking = "\n".join(
        f"- {r['model']}: {r['mean_macro_f1']:.6f} (SD {r['seed_sd']:.6f})."
        for r in sorted(comparison, key=lambda r: r["mean_macro_f1"], reverse=True)
    )
    delta = selection["paired_primary_differences"]
    doc(
        "MODEL_SELECTION.md",
        f"""# Prespecified selection outcome

Best evidence candidate: {selection["best_evidence"]}; best conventional control:
{selection["best_control"]}. Paired primary differences: {delta}.
Mean native C10/C25 difference: {selection["native_mean_difference"]:.9f}.
Stage B trigger: {selection["stage_b_trigger"]}. The frozen directional consistency
criterion was not satisfied. No end-to-end confirmation or architecture search was
run. LR selection used all three seeds; all42 attempted runs are retained.
Retain the best conventional candidate for future benchmark review. This does not
amend the planned GRU-D primary comparison; PointNet remains mandatory. Any primary
comparison amendment requires explicit scientific approval before calibration/test.
""",
    )
    doc(
        "SCIENTIFIC_DECISION.md",
        f"# Scientific decision\n\n{decision}\n\nDevelopment only. "
        "No superior recognition mechanism or novelty established.",
    )
    doc(
        "LIMITATIONS.md",
        """# Limits

Three paired seeds are sensitivity replicates,not independent participant studies.
Repeated model/LR selection on31 development takes can overfit validation. Frozen
backbones were already selected on this validation set. No held-out conclusion.
P4/P5 separate a mechanism with matched information/capacity; GRU-D differs in both
capacity and recurrence. The head BatchNorm batch64 differs from old end-to-end32;
old predictions are external references only. StageA cannot establish end-to-end
ranking or encoder-capacity causation. Early stopping/caps do not prove convergence.
Persistent centered voxels approximate recurring scene geometry,not verified human
segmentation or furniture identities. Translation of already centered coordinates
differs from translation before preprocessing and does not simulate new occlusions.
Availability descriptors inherit nominal200ms-grid and195ms-export limitations.
No claim of eliminated shortcuts,cross-person/environment generalization or novelty.
No calibration,final-test,purged observations or Phase008 execution.
""",
    )
    doc(
        "SHORTCUT_DIAGNOSTICS.md",
        f"""# Development shortcut diagnostics

Current interventions use original PointNet and selected P1 on clean validation only;
all anchors are retained,removed-all clouds become unavailable,empty prior applies.
P1 uses the original backbone and its selected head, without explicit descriptors.
All intervention comparisons use physical batch16 and BF16 within diagnostic runs;
rounding can differ from the batch32 embedding extraction and batch128 head evaluation.
Diagnostics are post-selection and cannot change architecture or hyperparameters.
Post-centering x/y shifts of0.5m test coordinate sensitivity under the assumption
that label stays unchanged; they are not physical translations of the full sensor
acquisition. Translating raw cloud coordinates before own-cloud median centering
cancels algebraically,apart from finite precision; it cannot validate viewpoint invariance.

Persistent0.5m centered voxel proxy fitted on72 clean training takes only,threshold
80% take occurrence: {diagnostics["proxy"]["voxel_count"]} voxels. Background-only,
proxy-removed and random-deletion count-matched controls are applied on clean
validation without labels. Proxy is not verified foreground/human segmentation;
centering means it is not a sensor-relative static-scene map. Results cannot name
furniture or recording locations as causes. Class recalls/confusion are reported.
No clean-reference localization is introduced into native-loss operational inference.

Historical Phase006 diagnostics remain: absolute position0.518623 clean,
acquisition order/date0.590580 clean,point count0.286045,availability0.184748,
spatial0.368811,temporal0.330687 averaged over seven conditions. These supervised
metadata probes are isolated from recognition. They suggest confounding risk,
not that identifiers were recognition inputs or that all contextual shortcuts vanish.

V1 inference-only interventions use all6076 validation cases per seed and identical
frozen checkpoints. Original function is checked exactly before removing terms.
Their scores are not retrained ablations and cannot isolate training-time causation.

## Observed aggregate scores

{observed}

The persistent proxy retains {retained_fraction:.2%} of clean observed points;
its removal therefore leaves only {1 - retained_fraction:.2%}. The count-matched
random removal is essential: a similarly poor result after both removals is not
evidence that the proxy isolated scene rather than human geometry. Persistent
voxels can include common human locations/poses and shared recording geometry.
Neither furniture dependence nor its absence is established. The centered shift
results show coordinate sensitivity under this intervention, not physical
sensor-translation or cross-environment generalization.
""",
    )
    capped = sum(r["epochs"] == 42 for r in runs)
    winner = next(r for r in aggregate if r["model"] == selection["best_control"])

    def diagnostic_mean(category, name):
        return next(
            r["mean_macro_f1"]
            for r in secondary
            if r["category"] == category and r["intervention"] == name
        )

    doc(
        "REPORT.md",
        f"""# Phase 007 — Évaluation contrôlée sur le développement

Décision scientifique : **{decision}**.

Les 42 entraînements prévus (sept agrégations, deux taux d'apprentissage et trois
graines) ont été exécutés sur les mêmes embeddings PointNet gelés par graine.
Les 72 prises d'entraînement et 31 de validation sont les seules observations
accessibles. Les 98 autres prises restent scellées. Aucun nouveau décodage,
masque de corruption expérimentale, burst ou taux de perte de 50 % n'a été généré.

Macro-F1 moyen sur les sept conditions, avec pondération égale des prises :

{ranking}

Le meilleur candidat avec descripteurs est {selection["best_evidence"]} ; le meilleur
contrôle conventionnel est {selection["best_control"]}. Les différences appariées
(candidat moins contrôle) sont {delta}. Sur C10/C25, la différence moyenne vaut
{selection["native_mean_difference"]:.6f}.
La règle de cohérence fixée avant entraînement n'est pas satisfaite. Aucun
réentraînement complet conditionnel n'a donc été déclenché. Le mécanisme proposé
n'a pas démontré le bénéfice additionnel nécessaire ; le benchmark contrôlé garde
son intérêt scientifique. Le résultat négatif de V1 est préservé.

Les trois checkpoints refactorisés reproduisent exactement les 18 228 vecteurs de
probabilités historiques de validation. Les contrôles P0 à P5 ont le même encodeur
par graine et la même initialisation de tête ; P4 reçoit les mêmes informations que P5.
P0 réentraîné et PointNet historique ne sont pas confondus.
L'amélioration par rapport à la phase 006 ne peut donc pas être attribuée aux
descripteurs de fiabilité : le contrôle moyen P0 bénéficie lui aussi du nouveau
protocole de tête. Pour P1, le score propre vaut {winner["clean_macro_f1"]:.6f},
contre {winner["native_C_macro_f1"]:.6f} en moyenne sur C10/C25. Les rappels moyens
debout et marche sont {winner["standing_recall"]:.6f} et {winner["walking_recall"]:.6f}.

{capped} essais sur 42 atteignent le plafond de 42 époques ; les courbes, pertes
et arrêts sont fournis. L'exposition par époque est appariée, mais le nombre final
d'époques varie avec l'arrêt anticipé commun. La baisse de la perte d'entraînement
accompagnée d'un recul en validation suggère un surajustement dans plusieurs essais.
Ni arrêt anticipé ni plafond ne prouvent une convergence optimale. Le budget ne
permet pas de conclure que les hyperparamètres sont optimaux.

Les scores absolus, la dégradation par rapport à la condition propre, les rappels
debout/marche et la variabilité entre graines figurent dans les tableaux. Les
interventions V1 et P5 sans réentraînement sont des analyses de sensibilité des
fonctions apprises, pas des ablations réentraînées. Le fond persistant est ajusté
sur l'entraînement uniquement ; il ne constitue pas une segmentation humaine
vérifiée. Les mesures de latence distinguent la tête sur embeddings en mémoire
du PointNet complet ; elles excluent les entrées-sorties et la reconstruction PCAP.

Le proxy persistant retient {retained_fraction:.2%} des points. Pour P1, le score
avec ces seuls points vaut {diagnostic_mean("selected_P1", "background_proxy_only"):.6f}.
Après leur retrait, il vaut {diagnostic_mean("selected_P1", "background_proxy_removed"):.6f},
contre {diagnostic_mean("selected_P1", "random_matched_removed"):.6f} avec une suppression
aléatoire conservant autant de points. La perte massive de géométrie empêche
d'attribuer cet effet au fond seul. Les translations de 0,5 m après centrage donnent
{diagnostic_mean("selected_P1", "centered_shift_x_plus_0.5m"):.6f} sur x et
{diagnostic_mean("selected_P1", "centered_shift_y_plus_0.5m"):.6f} sur y : ce sont des
sensibilités aux coordonnées normalisées, pas des expériences de nouvelle acquisition.
Les risques de raccourcis contextuels et de confusion avec l'ordre d'acquisition
restent ouverts.

Ces performances ne constituent ni test final, ni preuve de généralisation entre
personnes ou environnements, ni validation de nouveauté. La comparaison principale
GRU-D n'est pas modifiée implicitement. PointNet reste un comparateur obligatoire.
Les archives, rapports et checkpoints antérieurs ont été vérifiés inchangés.
Toute calibration, tout test final et toute phase 008 restent hors périmètre.
""",
    )
    doc(
        "HANDOFF.md",
        f"""# Handoff

Decision: {decision}. Review MODEL_SELECTION,paired effects,per-class tables and
shortcut limitations. No calibration/test opening is authorized. Checkpoints,
embeddings and predictions remain local under outputs/phase_007. Resume StageA
with scripts/run_phase_007.py train; it checks frozen config/source and completed
runs. Do not extend budgets or reinterpret the failed conditional trigger.
Prior archives/reports/checkpoints verified unchanged. Existing planned GRU-D
comparison and mandatory PointNet remain; amendments require scientific approval.
""",
    )
    figures = REPORT / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        [r["model"] for r in comparison],
        [r["mean_macro_f1"] for r in comparison],
        xerr=[r["seed_sd"] for r in comparison],
        color=["#3267a8" if r["stage"] == "A_frozen_backbone" else "#9a9a9a" for r in comparison],
        capsize=3,
    )
    ax.set(
        xlabel="Development take-equal Macro-F1 (three-seed SD)",
        xlim=(0, 1),
        title="Blue: frozen-backbone Stage A; gray: historical external references",
    )
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(figures / "architecture_comparison.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for family in families:
        values = [
            np.mean(
                [r["macro_f1"] for r in condrows if r["model"] == family and r["condition"] == c]
            )
            for c in conditions
        ]
        ax.plot(conditions, values, marker="o", label=family)
    ax.set(ylabel="Development Macro-F1", ylim=(0, 1))
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(figures / "condition_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    palette = plt.get_cmap("tab10")
    for family_index, family in enumerate(families):
        lr = selected[family]["lr"]
        for seed_index, seed in enumerate(config["seeds"]):
            history = [
                r for r in curves if r["family"] == family and r["seed"] == seed and r["lr"] == lr
            ]
            axes[0].plot(
                [r["epoch"] for r in history],
                [r["training_loss"] for r in history],
                alpha=0.65,
                color=palette(family_index),
                linestyle=["-", "--", ":"][seed_index],
            )
            axes[1].plot(
                [r["epoch"] for r in history],
                [r["validation_score"] for r in history],
                alpha=0.65,
                color=palette(family_index),
                linestyle=["-", "--", ":"][seed_index],
                label=family if seed == config["seeds"][0] else None,
            )
    axes[0].set(xlabel="Epoch", ylabel="Weighted training loss", yscale="log")
    axes[1].set(xlabel="Epoch", ylabel="Development primary Macro-F1")
    axes[1].legend(ncol=2)
    fig.suptitle("Solid / dashed / dotted: paired seeds 1 / 2 / 3")
    fig.tight_layout()
    fig.savefig(figures / "training_curves.png", dpi=180)
    plt.close(fig)
    # Only allowlisted scientific reports and first-party revision code enter review.
    files = list(REPORT.rglob("*"))
    files += list((ROOT / "src/lidar_debias/architecture_revision").glob("*.py"))
    files += [
        ROOT / f"scripts/{name}"
        for name in [
            "run_phase_007.py",
            "analyze_phase_007.py",
            "finalize_phase_007.py",
            "confirm_phase_007.py",
            "diagnose_phase_007.py",
            "measure_phase_007.py",
            "shortcut_selected_phase_007.py",
            "verify_phase_007.py",
        ]
    ]
    files += [
        ROOT / "configs/phase_007.yaml",
        ROOT / "docs/decisions/PHASE_007_AUTHORIZATION.md",
        ROOT / "tests/test_architecture_revision.py",
    ]
    files = sorted({p for p in files if p.is_file() and p.name != "FILE_MANIFEST_SHA256.txt"})
    manifest = REPORT / "FILE_MANIFEST_SHA256.txt"
    manifest.write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files)
    )
    files.append(manifest)
    archive = ROOT / "artifacts/phase_007_review.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for p in files:
            zipped.write(p, p.relative_to(ROOT).as_posix())
    archive.with_suffix(".zip.sha256").write_text(f"{sha256_file(archive)}  {archive.name}\n")
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        import hashlib

        for line in zipped.read("reports/phase_007/FILE_MANIFEST_SHA256.txt").decode().splitlines():
            expected, name = line.split("  ", 1)
            assert hashlib.sha256(zipped.read(name)).hexdigest() == expected
        assert zipped.read("reports/phase_007/REPORT.md") == (REPORT / "REPORT.md").read_bytes()
    print(f"Archive verified: {len(files)} entries; SHA256 {sha256_file(archive)}")


if __name__ == "__main__":
    main()
