"""Scientific synthesis artifacts for the completed locked benchmark only."""

import hashlib
import json
import platform
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"
REPORT = ROOT / "reports/phase_009"


def read(path):
    return json.loads(path.read_text())


def doc(name, text):
    (REPORT / name).write_text(text.strip() + "\n", encoding="utf-8")


def appendix(name, text):
    doc(name, (REPORT / name).read_text(encoding="utf-8") + "\n\n" + text)


def figure(fig, name):
    fig.tight_layout()
    fig.savefig(REPORT / "figures" / f"{name}.png", dpi=300)
    fig.savefig(REPORT / "figures" / f"{name}.pdf")
    plt.close(fig)


def main():
    complete = read(OUT / "execution_complete.json")
    analysis = read(OUT / "analysis_complete.json")
    assert complete["cases"] == 2912 and complete["evaluations"] == 72800
    assert read(OUT / "independent_pipeline_audit.json")["all_budgets_and_availability_verified"]
    verification = read(OUT / "independent_metrics_verification.json")
    assert verification["passed"]
    baseline = read(OUT / "historical_integrity.local.json")
    for path, expected in baseline.items():
        assert sha256_file(ROOT / path) == expected, path
    phase008 = read(ROOT / "reports/phase_008/FINAL_BENCHMARK_LOCK.json")
    for path, expected in phase008["components"].items():
        assert sha256_file(ROOT / path) == expected
        copied = REPORT / "frozen_phase008" / path
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, copied)
        assert sha256_file(copied) == expected
    models = read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")["models"]
    for model in models:
        assert all(sha256_file(ROOT / p) == h for p, h in model["paths"].items())
    df = pd.read_csv(REPORT / "FINAL_RECOGNITION_RESULTS.csv", dtype={"model_seed": str})
    comparison = pd.read_csv(REPORT / "CONDITION_COMPARISON.csv")
    pairs = pd.read_csv(REPORT / "PRIMARY_PAIRED_SEED_EFFECTS.csv")
    primary = pd.read_csv(REPORT / "PRIMARY_ENDPOINT.csv").iloc[0]
    temporal = pd.read_csv(REPORT / "TEMPORAL_AVAILABILITY.csv")
    temporal = temporal.rename(
        columns={
            "mean_native_scans_merged": "mean_paired_native_scans_merged_reference",
            "mean_clean_scans_split": "mean_paired_clean_scans_split_reference",
            "mean_callbacks": "mean_paired_native_callbacks_reference",
            "mean_exports": "mean_paired_native_exports_reference",
        }
    )
    clean_timing = temporal[temporal.mechanism == "clean"].iloc[0]
    for quantity in ["callbacks", "exports"]:
        temporal[f"mean_operational_{quantity}_full_capture"] = np.where(
            temporal.arm.isin(["A", "B"]),
            clean_timing[f"mean_paired_native_{quantity}_reference"],
            temporal[f"mean_paired_native_{quantity}_reference"],
        )
    temporal.to_csv(REPORT / "TEMPORAL_AVAILABILITY.csv", index=False)
    geometry = pd.read_csv(REPORT / "REALIZED_LOSS_BUDGETS.csv")
    selective = pd.read_csv(REPORT / "SELECTIVE_RESULTS.csv", dtype={"model_seed": str})
    curves = pd.read_csv(REPORT / "RISK_COVERAGE_RESULTS.csv", dtype={"model_seed": str})
    probabilities = pd.read_csv(
        REPORT / "CALIBRATION_TRANSFER_RESULTS.csv", dtype={"model_seed": str}
    )
    differences = []
    for keys, rows in df[df.mechanism != "clean"].groupby(
        ["model", "model_seed", "mechanism", "rate", "corruption_seed"]
    ):
        arms = rows.set_index("arm").macro_f1
        differences.append(
            dict(
                zip(
                    ["model", "model_seed", "mechanism", "rate", "corruption_seed"],
                    keys,
                    strict=True,
                )
            )
            | {
                "A_minus_B": arms["A"] - arms["B"],
                "B_minus_C": arms["B"] - arms["C"],
                "A_minus_C": arms["A"] - arms["C"],
            }
        )
    pd.DataFrame(differences).to_csv(REPORT / "SECONDARY_PAIRED_CONTRASTS.csv", index=False)
    recording_data = pd.read_csv(OUT / "recording_results.local.csv", dtype={"model_seed": str})
    paired_recordings = []
    for keys, rows in recording_data[recording_data.mechanism != "clean"].groupby(
        ["model", "model_seed", "mechanism", "rate", "corruption_seed"]
    ):
        pivot = rows.pivot(index="take", columns="arm", values="accuracy")
        assert pivot.shape == (32, 3)
        for first, second in [("A", "B"), ("B", "C"), ("A", "C")]:
            values = (pivot[first] - pivot[second]).to_numpy()
            paired_recordings.append(
                dict(
                    zip(
                        ["model", "model_seed", "mechanism", "rate", "corruption_seed"],
                        keys,
                        strict=True,
                    )
                )
                | {
                    "contrast": first + "-" + second,
                    "metric": "paired recording accuracy difference",
                    "recordings": 32,
                    "mean": values.mean(),
                    "sd": values.std(ddof=1),
                    "minimum": values.min(),
                    "q25": np.quantile(values, 0.25),
                    "median": np.median(values),
                    "q75": np.quantile(values, 0.75),
                    "maximum": values.max(),
                    "positive_recordings": int((values > 0).sum()),
                    "negative_recordings": int((values < 0).sum()),
                }
            )
    pd.DataFrame(paired_recordings).to_csv(REPORT / "PAIRED_RECORDING_VARIATION.csv", index=False)
    model_contrasts = []
    for keys, rows in df.groupby(["mechanism", "rate", "arm", "corruption_seed"]):
        for seed in ["6061001", "6061002", "6061003"]:
            subset = rows[rows.model_seed == seed].set_index("model").macro_f1
            for first, second in [("trust", "grud"), ("P5", "P1"), ("P5", "P0")]:
                model_contrasts.append(
                    dict(zip(["mechanism", "rate", "arm", "corruption_seed"], keys, strict=True))
                    | {
                        "model_seed": seed,
                        "contrast": first + "-" + second,
                        "macro_f1_difference": subset[first] - subset[second],
                    }
                )
    pd.DataFrame(model_contrasts).to_csv(REPORT / "MODEL_PAIRED_CONTRASTS.csv", index=False)
    ranks = comparison.copy()
    ranks["rank"] = ranks.groupby(["mechanism", "rate", "arm"]).macro_f1.rank(
        ascending=False, method="min"
    )
    ranking_consistency = []
    for (mechanism, rate), rows in ranks[ranks.mechanism != "clean"].groupby(["mechanism", "rate"]):
        for first, second in [("A", "B"), ("B", "C"), ("A", "C")]:
            pivot = rows.pivot(index="model", columns="arm", values="rank")
            ranking_consistency.append(
                {
                    "mechanism": mechanism,
                    "rate": rate,
                    "contrast": first + "-" + second,
                    "descriptive_spearman_rho": spearmanr(pivot[first], pivot[second]).statistic,
                }
            )
    pd.DataFrame(ranking_consistency).to_csv(REPORT / "RANKING_CONSISTENCY.csv", index=False)
    aurc = (
        curves.groupby(
            ["model", "model_seed", "mechanism", "rate", "arm", "corruption_seed", "method"]
        )[["aurc", "partial_aurc", "maximum_coverage", "shared_domain_max"]]
        .first()
        .reset_index()
    )
    aurc.to_csv(REPORT / "AURC_RESULTS.csv", index=False)
    seedmeans = (
        selective.groupby(["model", "mechanism", "rate", "arm", "method", "calibration_target"])[
            ["coverage", "risk", "calibration_coverage"]
        ]
        .mean()
        .reset_index()
    )
    risk_counts = (
        selective.groupby(["model", "mechanism", "rate", "arm", "method", "calibration_target"])
        .risk.agg(["count", "size", "mean"])
        .reset_index()
    )
    risk_counts = risk_counts.rename(
        columns={
            "count": "defined_risk_seed_instances",
            "size": "total_seed_instances",
            "mean": "conditional_mean_risk_defined_seeds",
        }
    )
    seedmeans = seedmeans.merge(
        risk_counts, on=["model", "mechanism", "rate", "arm", "method", "calibration_target"]
    )
    seedmeans.loc[
        seedmeans.defined_risk_seed_instances < seedmeans.total_seed_instances, "risk"
    ] = np.nan
    seedmeans.to_csv(REPORT / "SELECTIVE_AGGREGATES.csv", index=False)
    transfer = (
        probabilities.groupby(["model", "mechanism", "rate", "arm", "scaling"])[
            ["nll", "brier", "ece"]
        ]
        .mean()
        .reset_index()
    )
    transfer.to_csv(REPORT / "CALIBRATION_TRANSFER_AGGREGATES.csv", index=False)
    domain = read(REPORT / "COMMON_COVERAGE_DOMAINS.json")
    checks = []
    takes = []
    for folder in (OUT / "predictions").iterdir():
        takes.append(read(folder / "complete.json"))
        for p in folder.glob("*.npz"):
            metadata = read(p.with_suffix(".json"))
            if metadata["reference_checked"] and metadata["arm"] in {"C", "clean"}:
                checks.append(metadata)
    reference_points = sum(r["reference_points"] for r in checks)
    status = "READY_FOR_FINAL_SCIENTIFIC_SYNTHESIS"
    delta = float(primary.delta_A_minus_C)
    if np.all(pairs.A_minus_C < 0):
        characterization = "Difference opposite to the initial expectation."
    elif np.any(pairs.A_minus_C > 0) and np.any(pairs.A_minus_C < 0):
        characterization = "Mixed or condition-dependent difference."
    elif np.all(pairs.A_minus_C == 0):
        characterization = "Small or no clear difference."
    else:
        characterization = "Clear descriptive mechanism-dependent difference."
    # This descriptive label is not an acceptance criterion or superiority threshold.
    characterization_fr = {
        "Clear descriptive mechanism-dependent difference.": (
            "Différence descriptive nette selon le mécanisme."
        ),
        "Mixed or condition-dependent difference.": (
            "Différence hétérogène ou dépendante de la condition."
        ),
        "Small or no clear difference.": "Différence faible ou sans tendance nette.",
        "Difference opposite to the initial expectation.": (
            "Différence opposée à l’attente initiale."
        ),
    }[characterization]
    summary = {
        "operational_status": status,
        "primary_evidence": characterization,
        "primary_evidence_fr": characterization_fr,
        "delta": delta,
        "paired_minimum": float(primary.minimum),
        "paired_maximum": float(primary.maximum),
        "positive_pairs": int(primary.positive_pairs),
        "negative_pairs": int(primary.negative_pairs),
        "no_population_inference": True,
        "all_findings_retained": True,
        "no_phase010": True,
    }
    (REPORT / "ACCEPTANCE.json").write_text(
        json.dumps(
            summary | complete | {"historical_integrity": True, "independent_verification": True},
            indent=2,
        )
    )
    p1 = comparison[comparison.model == "P1"]
    primary_msp = seedmeans[
        (seedmeans.model == "P1")
        & (seedmeans.mechanism == "burst")
        & (seedmeans.rate == 0.5)
        & (seedmeans.arm == "C")
        & (seedmeans.method == "msp")
    ]
    msp_text = "\n".join(
        f"- Cible de calibration {r.calibration_target:.0%} : "
        f"couverture test {r.coverage:.6f}, risque "
        + (f"{r.risk:.6f}" if pd.notna(r.risk) else "indéfini")
        + f" ({int(r.defined_risk_seed_instances)}/{int(r.total_seed_instances)} "
        + "risques de graine définis)."
        for r in primary_msp.itertuples()
    )
    primary_means = pairs.mean(numeric_only=True)
    primary_timing = (
        temporal[(temporal.mechanism == "burst") & (temporal.rate == 0.5)]
        .groupby("arm")
        .mean(numeric_only=True)
    )
    primary_geometry = (
        geometry[(geometry.mechanism == "burst") & (geometry.rate == 0.5)]
        .groupby("arm")
        .mean(numeric_only=True)
    )
    primary_ranks = comparison[
        (comparison.mechanism == "burst") & (comparison.rate == 0.5) & (comparison.arm == "C")
    ].sort_values("macro_f1", ascending=False)
    primary_transfer = transfer[
        (transfer.model == "P1")
        & (transfer.mechanism == "burst")
        & (transfer.rate == 0.5)
        & (transfer.arm == "C")
    ].set_index("scaling")
    rank_text = "\n".join(f"- {r.model}: {r.macro_f1:.6f}." for r in primary_ranks.itertuples())
    doc(
        "EXECUTIVE_SUMMARY.md",
        f"""# Synthèse exécutive

Décision opérationnelle : {status}.
Caractérisation descriptive : {characterization_fr}
Critère principal A−C : {delta:.9f}, plage des 15 paires
[{primary.minimum:.9f},{primary.maximum:.9f}].
Les 32 prises, 960 masques, 2 912 cas prise-condition et 72 800 évaluations modèle/prise
sont complets. Aucun entraînement ni recalibration. Aucun accès aux 33 prises purgées.
Une différence nulle,négative ou hétérogène conserve sa validité scientifique.
Le participant et la salle sont uniques ; aucune généralisation populationnelle.
""",
    )
    doc(
        "FINAL_TEST_ACCESS_AUDIT.md",
        f"""# Final-test access audit

Exactly32 assigned test takes read. Dedicated guard denied169 non-test recordings,
including33 purged. Six exploratory takes excluded by frozen partition check.
Partition SHA remained unchanged. Raw PCAP,calibration and session hashes verified
before/after each take; all32 raw_unchanged flags true. Detailed identities stay local.
No training,validation or calibration observations reopened for selection. Frozen
weights/calibration tables are permitted immutable inputs,not new fitting data.
Audit: {json.dumps(complete["audit"])}.
""",
    )
    doc(
        "BENCHMARK_COMPLETENESS.md",
        """# Completeness

32 test takes ×30 paired packet masks=960 masks. Three arms give2880 corrupted
take cases; add32 unique clean cases=2912. Each case evaluates25 frozen instances,
giving72800. Accounting is not independent evidence. All91 condition groups contain
all32 takes. No seeds,models,rates or mechanisms silently reduced. No failed case
was substituted with a successful condition. Intermediate geometry was ephemeral.
""",
    )
    doc(
        "PIPELINE_VALIDATION.md",
        f"""# Pipeline and independent count audit

{len(checks)} direct-reference passes,including32 zero-loss and24 prespecified
positive checks on first test take per class,all six mechanism/rate combinations,
seed8090101. Compared {reference_points} XYZI/provenance points exactly,with
callback/tail and applicable timestamps exact; DIFOP retained. This extends direct
validation to50% and burst32 before recognition outcome interpretation.
All960 packet masks persisted locally with hashes. Independent block-count audit
verified all2912 case budgets and window availabilities. A/B budgets match before
downstream processing; B/C share exactly the same persisted masks. Scan splitting/
merging computed from point-supported clean/native block membership,not inferred
from segment-count differences. Causal clipping and maximum export gaps measured
with packet-host receipt times,not independently verified laser firing times.
Two-second horizon,one-second stride,three-second prefix,1024 points,32 slots.
No actual truncation permitted by executable assertion. Native scan boundaries
are recomputed,not forced to clean boundaries. No raw corruption clouds retained.
Burst32 denotes the frozen selection of32-consecutive-MSOP blocks. Adjacent
selected blocks can form longer loss runs; the final block can be shorter.
REALIZED_PACKET_RUNS.csv reports these observed runs and receipt-time spans,
without redefining the generator or treating nominal rates as realized rates.
Shared-backbone parity and all25 empty fallbacks verified on synthetic input before
test access; exact original PointNet shared/unshared logits checked on every clean
test batch. Recognition sources frozen; metric/audit implementation is separate.
""",
    )
    doc(
        "PRIMARY_ENDPOINT_ANALYSIS.md",
        f"""# Frozen primary endpoint

P1,50% burst32,H2s. Per model/corruption seed: pool four-class confusion matrices
with inverse anchors-per-take sample weights,then compute MacroF1. Subtract C from
A within each pair; equal average across3×5 pairs. No best seed or favourable-rate
selection. Delta={delta:.12f}; range[{primary.minimum:.12f},{primary.maximum:.12f}].
All15 differences in PRIMARY_PAIRED_SEED_EFFECTS.csv. Positive pairs:
{int(primary.positive_pairs)},negative:{int(primary.negative_pairs)}. Directional
label: {characterization} This is descriptive,not statistical superiority,
equivalence or a population claim. Acceptance is independent of direction.
""",
    )
    doc(
        "MECHANISTIC_COMPARISONS.md",
        """# Mechanistic contrasts

All paired A−B,B−C,A−C effects retained by model seed,mask seed,severity and
mechanism in SECONDARY_PAIRED_CONTRASTS.csv. Absolute MacroF1 and clean degradation
reported together. B/C shares packet masks but can differ in available points,
native scan membership,causal clipping,callbacks,exports and temporal gaps. It is
not a perfectly isolated temporal causal effect. Counts and membership audits
quantify these mechanisms separately. Repeated window point counts are not counts
of unique physical measurements; native full-capture retention is labelled separately.
""",
    )
    doc(
        "MODEL_COMPARISON.md",
        """# Locked model comparisons

P1 stays primary irrespective of test ranking. All25 frozen instances retained.
Ranks average within family equally over prespecified model/corruption seeds.
Clean appears once per model seed. Prior has one deterministic instance; repetitions
under corruption are accounting cases,not independent model fits. P5−P1,P5−P0 and
original compact Trust−compact GRU-D remain in MODEL_PAIRED_CONTRASTS.csv.
No new model is selected or tuned from final-test results. Ranking correlations
are descriptive summaries across nine fixed families,not population tests.
""",
    )
    doc(
        "SELECTIVE_PREDICTION_ANALYSIS.md",
        f"""# Frozen selective prediction

MSP primary; margin,negative entropy,temperature confidence secondary. Apply only
frozen Phase008 thresholds and per-instance temperatures. No refitting. Achieved
test coverage reported instead of assuming50/70/90% transfers. Empty windows
always abstain; ordinary recognition uses uniform-prior forced fallback. No
accepted prediction means undefined risk (blank CSV),never zero. Tie groups kept
whole with >= threshold. All2912 case denominators retained.
An equal-seed mean risk is reported only when all seed-specific risks are defined;
otherwise it remains undefined. The defined-seed count and explicitly conditional
mean over defined risks are separately labelled,never silently substituted.
Retrospective risk-coverage curves reorder test scores solely for description;
they are not operational thresholds. CSV curves are101 plotting grid points;
AURC uses every tied score group exactly with right-step integration. Shared partial
AURC domain is [0,{domain["minimum"]:.12f}],minimum attainable weighted coverage
across all91 conditions. Domains measured,not assumed equal. Domain equality:
{domain["all_domains_identical"]}. Full AURC ends at each actual attainable coverage.
No conformal,finite-sample,distribution-free or deployment risk guarantee.
""",
    )
    doc(
        "CALIBRATION_TRANSFER.md",
        """# Calibration transfer

Frozen scalar temperatures preserve class argmax. NLL,Brier and15-bin ECE evaluated
on each test condition and seed; no loss severity or clean oracle confidence input.
Phase008 calibration-fit scores and final-test scores are distinct populations.
Severe/burst conditions were reserved from recognition selection and calibration,
but related packet mechanisms were explored in the earlier six-take pilot.
No guarantee that temperature improves every metric or ranking under domain shift.
""",
    )
    doc(
        "STATISTICAL_INTERPRETATION.md",
        """# Descriptive context-conditional interpretation

Equal take weighting uses pooled weighted confusion,not average single-class take
MacroF1. Seeds/overlapping anchors/corruption variants are not independent people.
Recording accuracy variation and nominal block summaries retained; nominal test
blocks are not verified independent acquisition sessions. No population-level
significance,unsupported generalization or equivalence inference. A small A−C
difference does not establish equivalence; a large one does not establish practical
generalization. Four classes:standing,walking,sitting,lying; lying is not fall detection.
""",
    )
    doc(
        "NEGATIVE_RESULTS.md",
        """# Negative and inconclusive evidence retained

Prior V1/V2 recognition mechanisms did not establish additional value over strong
conventional controls. P1 was frozen before test. All negative A−B,B−C,A−C and
model effects remain in tables; no selection by favourable condition or seed.
Small clean degradation of a weak model is not evidence of robustness. Absolute
performance and degradation appear together. No hypothesis direction gates phase
completion. Any null or opposite primary direction remains a valid benchmark result.
""",
    )
    limitations = """# Limits and threats

Single participant and single room; repeated development selection and one
calibration population. Acquisition-order,date,absolute-position,persistent-scene
and translation diagnostics remain threats. Full-scene success does not establish
human-only geometry. No new test-driven interventions or architecture search.
Nominal acquisition blocks are not independent verified sessions. Packet receipt
timestamps are proxies for physical timing; nominal missingness placeholders are
not verified missing sensor observations. Automatically generated geometry is not
independently verified human ground truth. B/C bundles membership,point-availability,
causal and timing effects. Severe-loss mechanistic interpretation is measured
within this frozen pipeline,not universal hardware behaviour. GPU arithmetic uses
the frozen BF16/eval contract; batch32 and callback-dependent time length preserved.
No unsupported population significance,equivalence or deployment risk guarantees.
No purged observations,redistribution,publication or Phase010.
"""
    doc("THREATS_TO_VALIDITY.md", limitations)
    doc("LIMITATIONS.md", limitations)
    doc(
        "SCIENTIFIC_DECISION.md",
        f"# Scientific decision\n\n{status}\n\nPrimary evidence: {characterization}\n\n"
        "No Phase010 execution or publication authorized.",
    )
    doc(
        "HANDOFF.md",
        f"""# Handoff

Status:{status}. Review primary15 paired effects,independent verification,full
condition matrix,mechanism counts and frozen-threshold transfer. All results fixed;
do not retrain,recalibrate or select a favourable final condition. Raw captures,
packet masks,detailed identities and prediction evidence remain local. Review
archive contains sanitized aggregates only. Explicit new authorization is required
for any next phase,additional exploratory intervention or publication.
The seven Phase008 lock inputs are copied byte-for-byte under frozen_phase008
for review; original paths/hashes are in RUN_PROVENANCE. Existing project sources,
private frozen weights and authorized raw captures are required for reproduction.
""",
    )
    doc(
        "REPORT.md",
        f"""# Phase 009 — Benchmark final verrouillé

Décision opérationnelle : **{status}**.
Caractérisation descriptive : **{characterization_fr}**

Les 32 prises de test, 960 masques de paquets, 2 912 cas prise-condition et
72 800 évaluations prise-instance sont complets. Les neuf familles et 25 instances
gelées sont conservées. Aucune modification de poids, température, seuil ou partition.
Les 33 prises purgées restent fermées. La condition propre n'est comptée qu'une fois.

Une première tentative a été arrêtée après détection d'une conversion inutile en
float32 des sorties Random Forest. Elle est conservée séparément, sans contribuer
aux résultats finaux. La révision R1 restitue le float64 de la phase 008 et relance
toute la matrice. Aucun score agrégé ni effet principal n'a servi à cette correction ;
aucun modèle ou paramètre n'a été réajusté. Les détails figurent dans SOURCE_REVISION.md.

Le critère principal préspécifié est MacroF1(P1,A) moins MacroF1(P1,C), à 50 % de
pertes en rafales de 32 paquets et fenêtres causales de 2 secondes. La différence
moyenne est **{delta:.9f}** ; les 15 paires couvrent [{primary.minimum:.9f},
{primary.maximum:.9f}], avec {int(primary.positive_pairs)} différences positives et
{int(primary.negative_pairs)} négatives. Chaque différence utilise une confusion
regroupée pondérant également les prises, puis les trois graines de modèle et cinq
graines de corruption sont moyennées à parts égales. Aucun seuil d'amélioration
rétrospectif, changement de critère ou sélection de graine favorable.

Les contrastes A/B/C, les sévérités, les deux mécanismes, les performances absolues,
les dégradations et les changements de classement sont tous fournis. B/C partage
le masque de paquets, mais mêle disponibilité des points, appartenance aux scans,
découpage causal et export temporel : ce n'est pas un effet temporel parfaitement isolé.
Les résultats négatifs antérieurs sur V1/V2 restent préservés ; P1 reste primaire.

Les {len(checks)} contrôles directs de référence comparent exactement
{reference_points} points XYZI et leur provenance, y compris les cas sévères et
en rafales. L'audit indépendant vérifie les budgets A/B et la disponibilité de toutes
les fenêtres ; les masques B/C sont identiques. Les mesures de fusion de scans,
de points écartés causalement et d'écarts temporels sont conservées séparément.

Pour P1 sous pertes natives à 50 % en rafales, application opérationnelle des seuils
MSP gelés, moyenne descriptive des graines :

{msp_text}

La couverture test n'est pas supposée égale à la cible de calibration. Toute fenêtre
indisponible entraîne une abstention ; sans prédiction acceptée, le risque est
indéfini. Les courbes rétrospectives ne remplacent pas ces seuils opérationnels.
Le domaine commun mesuré pour l'AURC partielle est [0,{domain["minimum"]:.9f}].
NLL, Brier, ECE à 15 intervalles et couverture par classe sont fournis sans recalibration.

Les variations entre prises, blocs nominaux et graines sont descriptives. Fenêtres,
variantes et graines ne sont pas des participants indépendants. Une personne et une
salle uniques limitent toute généralisation. Les risques de raccourcis contextuels
restent ouverts ; aucune preuve de géométrie exclusivement humaine, de détection
de chute, d'équivalence ou de garantie de risque n'est revendiquée.

Les sources, archives, checkpoints et paramètres historiques ont été vérifiés
inchangés. Les vérifications indépendantes, tests et contrôles Ruff sont joints.
Les données détaillées restent locales. Aucune publication, redistribution ou phase 010.
""",
    )
    appendix(
        "PRIMARY_ENDPOINT_ANALYSIS.md",
        f"""## Absolute performance

Equal means across the15 paired seeds: A={primary_means.macro_f1_A:.9f},
B={primary_means.macro_f1_B:.9f},C={primary_means.macro_f1_C:.9f}.
The primary contrast is a difference of MacroF1 values,not a claim about people.
""",
    )
    appendix(
        "MECHANISTIC_COMPARISONS.md",
        f"""## Observed severe-burst contrast

For P1,50% burst32: A−B={primary_means.A_minus_B:.9f},
B−C={primary_means.B_minus_C:.9f}. C outperforms fixed-membership B here;
native replay is not a universal additional recognition penalty.
Mean causal-window point retention relative to clean is
{primary_geometry.loc["B", "mean_causal_window_point_retention_vs_clean"]:.6f} for B,
{primary_geometry.loc["C", "mean_causal_window_point_retention_vs_clean"]:.6f} for C.
Mean available observations per2s window are
{primary_timing.loc["B", "mean_available_observations"]:.6f} and
{primary_timing.loc["C", "mean_available_observations"]:.6f}; mean maximum export gaps
are {primary_timing.loc["B", "mean_maximum_export_gap_ms"]:.6f}ms and
{primary_timing.loc["C", "mean_maximum_export_gap_ms"]:.6f}ms. These changes co-occur;
they do not isolate a unique cause. The frozen195ms export selection,scan membership,
sampling and centering can all contribute to B/C effects.
""",
    )
    appendix(
        "MODEL_COMPARISON.md",
        "## Native50% burst32 ranking\n\n"
        + rank_text
        + "\n\nP1 remains the prespecified primary; this ranking is descriptive,not selection.",
    )
    appendix(
        "CALIBRATION_TRANSFER.md",
        f"""## Observed P1 severe-burst transfer

Native C,50% burst32: raw NLL={primary_transfer.loc["raw", "nll"]:.6f},
temperature NLL={primary_transfer.loc["temperature", "nll"]:.6f}; raw ECE=
{primary_transfer.loc["raw", "ece"]:.6f},temperature ECE=
{primary_transfer.loc["temperature", "ece"]:.6f}. Temperature improves these means
but severe-condition confidence remains substantially miscalibrated.
Frozen-threshold actual coverage/risk,not calibration targets,are operational results.
""",
    )
    appendix(
        "NEGATIVE_RESULTS.md",
        f"""## Specific retained findings

B−C={primary_means.B_minus_C:.6f} under the primary P1 condition is opposite to
a simple universal native-penalty story. P5 and P1 have nearly identical mean
native severe-burst performance; small differences do not establish equivalence.
The prior's zero clean degradation accompanies MacroF1=0.1,not robust recognition.
Frozen coverage targets do not transfer numerically to severe native loss.
""",
    )
    appendix(
        "REPORT.md",
        f"""## Résultats secondaires et interprétation

Sous la condition principale, les moyennes de Macro-F1 sont A={primary_means.macro_f1_A:.6f},
B={primary_means.macro_f1_B:.6f}, C={primary_means.macro_f1_C:.6f}. Le contraste
B−C vaut {primary_means.B_minus_C:.6f} : C est meilleur que B dans ce cadre, malgré
le grand écart A−C. Une pénalité native supplémentaire universelle n'est donc pas établie.

Le budget moyen de points par fenêtre, rapporté à la condition propre, vaut
{primary_geometry.loc["B", "mean_causal_window_point_retention_vs_clean"]:.6f} en B et
{primary_geometry.loc["C", "mean_causal_window_point_retention_vs_clean"]:.6f} en C.
Le nombre moyen d'observations disponibles est respectivement
{primary_timing.loc["B", "mean_available_observations"]:.3f} et
{primary_timing.loc["C", "mean_available_observations"]:.3f}. Les effets sur les exports,
les scans, le découpage causal et l'échantillonnage accompagnent ces écarts sans en
isoler une cause unique. Aucune fenêtre entière n'est indisponible dans cette matrice ;
les pertes d'observations partielles restent mesurées et le repli vide est testé logiciellement.

La température gelée réduit la NLL moyenne de P1 sous pertes natives sévères de
{primary_transfer.loc["raw", "nll"]:.6f} à {primary_transfer.loc["temperature", "nll"]:.6f}, mais
l'ECE reste à {primary_transfer.loc["temperature", "ece"]:.6f}. Les objectifs de couverture de
calibration ne sont pas des garanties sur le test corrompu. Les écarts modestes entre
P1, P5, P0 et GRU-D fort ne constituent pas une preuve d'équivalence des architectures.
""",
    )
    doc(
        "TABLE_SCHEMA_NOTES.md",
        """# Availability table scope

Fields named paired_native_*_reference describe the native reconstruction paired
with a given mask,including when displayed beside A/B. They are not actual A/B
scan merging or callback counts. Operational full-capture callbacks/exports retain
clean schedules for A/B and native schedules for C. Window availability,clipping
and gaps are arm-specific independent measurements. No numerical source measurement
was changed by this explicit schema labelling.
""",
    )
    res = pd.read_csv(REPORT / "RESOURCE_USAGE.csv")
    resources = {
        "take_wall_seconds_sum": sum(t["seconds"] for t in takes),
        "replay_condition_seconds_sum": float(
            res[res.arm.isin(["C", "clean"])].replay_seconds_do_not_sum_across_arms.sum()
        ),
        "preprocessing_seconds_sum": float(res.preprocessing_seconds.sum()),
        "inference_seconds_sum": float(res.inference_seconds.sum()),
        "metric_seconds": analysis["seconds"],
        "metric_runtime_scope": "analysis wall including I/O and exact metrics",
        "independent_metric_verification_seconds": verification["seconds"],
        "gpu_allocated_peak": int(res.max_gpu_allocated_bytes.max()),
        "gpu_reserved_peak": int(res.max_gpu_reserved_bytes.max()),
        "prediction_disk_bytes": sum(
            p.stat().st_size for p in (OUT / "predictions").rglob("*") if p.is_file()
        ),
        "free_disk_bytes": shutil.disk_usage(ROOT).free,
        "cpu_peak_main": "not sampled",
        "gpu_peak_scope": "running process peaks; case rows are cumulative snapshots",
        "runtime_note": (
            "take wall excludes startup/model loading; replay and compute sub-times may overlap; "
            "no projected runtimes"
        ),
        "python": platform.python_version(),
        "failed_or_incomplete_cases": 0,
    }
    original = ROOT / "outputs/phase_009/predictions"
    old_complete = [read(p) for p in original.glob("*/complete.json")]
    old_cases = [
        p
        for p in original.glob("*/*.npz")
        if ".tmp." not in p.name and p.with_suffix(".json").exists()
    ]
    resources["accepted_execution_revision"] = 1
    resources["failed_or_incomplete_cases_scope"] = "accepted R1 matrix only"
    resources["preserved_excluded_first_attempt"] = {
        "completed_takes": len(old_complete),
        "persisted_cases": len(old_cases),
        "completed_take_wall_seconds": sum(t["seconds"] for t in old_complete),
        "reason": "RF precision correction; no fitted parameter or outcome-driven selection",
    }
    audit_resources = [
        read(p) for p in (OUT / "predictions").glob("*/independent_audit.local.json")
    ]
    resources["independent_pipeline_audit_seconds"] = sum(r["seconds"] for r in audit_resources)
    resources["cpu_peak_independent_audit_bytes"] = max(
        (r["audit_process_resources"]["peak_working_set_bytes"] or 0) for r in audit_resources
    )
    resources["cpu_memory_scope"] = (
        "independent audit processes only; main inference process was not sampled"
    )
    sample_file = OUT / "physical_gpu_samples.csv"
    if sample_file.exists():
        samples = pd.read_csv(sample_file)
        shutil.copyfile(sample_file, REPORT / "PHYSICAL_GPU_SAMPLES.csv")
        resources["physical_gpu_sampling"] = {
            "samples": len(samples),
            "maximum_observed_memory_MiB": float(samples.physical_memory_used_MiB.max()),
            "maximum_observed_temperature_C": float(samples.temperature_C.max()),
            "scope": (
                "whole-board point samples,not continuous peaks; "
                "distinct from framework allocations"
            ),
        }
    (REPORT / "RESOURCE_USAGE.json").write_text(json.dumps(resources, indent=2))
    provenance = {
        "phase008_lock": phase008,
        "execution_manifest": read(OUT / "execution_manifest.json"),
        "execution_sources": read(OUT / "execution_source_lock.json"),
        "synthetic_numerical_validation": read(OUT / "pre_access_numerical_validation.json"),
        "rf_precision": "float64; exact direct sklearn assignment asserted for all cases",
        "independent_audit_source": read(OUT / "audit_source_lock.json"),
        "analysis_sources": read(OUT / "analysis_source_lock.json"),
        "historical_files_verified": len(baseline),
        "independent_metrics": verification,
        "primary": summary,
        "checks": len(checks),
        "reference_points": reference_points,
    }
    (REPORT / "RUN_PROVENANCE.json").write_text(json.dumps(provenance, indent=2))
    (REPORT / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(np.arange(1, 16), pairs.A_minus_C, label="15 paired model/corruption seeds")
    ax.axhline(0, color="black", linewidth=1)
    ax.axhline(delta, color="tab:red", label="Equal seed mean")
    ax.set(
        xlabel="Paired seed index (not independent participants)",
        ylabel="Macro-F1 A minus C",
        title="Primary P1:50% burst32,H2s",
    )
    ax.legend()
    figure(fig, "primary_endpoint")
    mech = pd.DataFrame(differences)
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = []
    for (mechanism, rate), _rows in mech[mech.model == "P1"].groupby(["mechanism", "rate"]):
        labels.append(f"{mechanism}\n{rate:.0%}")
    x = np.arange(len(labels))
    for offset, column in [(-0.25, "A_minus_B"), (0.0, "B_minus_C"), (0.25, "A_minus_C")]:
        values = mech[mech.model == "P1"].groupby(["mechanism", "rate"])[column].mean()
        ax.bar(x + offset, values, width=0.25, label=column)
    ax.set(
        xticks=x,
        xticklabels=labels,
        ylabel="Mean paired Macro-F1 difference",
        title="P1 mechanistic contrasts; equal seed means",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    figure(fig, "mechanistic_comparisons")
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
    for ax, model in zip(axes.flat, sorted(comparison.model.unique()), strict=True):
        clean = float(
            comparison[
                (comparison.model == model) & (comparison.mechanism == "clean")
            ].macro_f1.iloc[0]
        )
        for mechanism in ["independent", "burst"]:
            rows = comparison[
                (comparison.model == model)
                & (comparison.mechanism == mechanism)
                & (comparison.arm == "C")
            ].sort_values("rate")
            ax.plot(
                np.r_[0, rows.rate] * 100, np.r_[clean, rows.macro_f1], marker="o", label=mechanism
            )
        ax.set(
            title=model,
            ylim=(0, 1),
            xlim=(0, 50),
            xlabel="Target loss (%)",
            ylabel="Take-equal Macro-F1",
        )
    axes.flat[0].legend()
    fig.suptitle("Native arm C; equal seed means; clean reference reused for display only")
    figure(fig, "severity_and_packet_mechanism")
    heat = ranks[ranks.mechanism != "clean"].copy()
    heat["label"] = (
        heat.mechanism + " " + (100 * heat.rate).astype(int).astype(str) + "% " + heat.arm
    )
    pivot = heat.pivot(index="model", columns="label", values="rank")
    fig, ax = plt.subplots(figsize=(12, 5))
    shown = ax.imshow(pivot.to_numpy(), vmin=1, vmax=9, aspect="auto", cmap="viridis_r")
    ax.set(
        yticks=np.arange(len(pivot)),
        yticklabels=pivot.index,
        xticks=np.arange(len(pivot.columns)),
        xticklabels=pivot.columns,
        title="Model ranking by corruption condition;1=best",
    )
    ax.tick_params(axis="x", rotation=75)
    fig.colorbar(shown, ax=ax, label="Descriptive rank")
    figure(fig, "ranking_changes")
    joined = p1.merge(
        geometry.groupby(["mechanism", "rate", "arm"])[
            [
                "mean_native_full_capture_reference_point_retention",
                "mean_causal_window_points",
                "mean_causal_window_point_retention_vs_clean",
            ]
        ]
        .mean()
        .reset_index(),
        on=["mechanism", "rate", "arm"],
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, rows in joined.groupby("arm"):
        ax.scatter(rows.mean_causal_window_point_retention_vs_clean, rows.macro_f1, label=arm)
    ax.set(
        xlim=(0, max(1.02, float(joined.mean_causal_window_point_retention_vs_clean.max()) * 1.03)),
        ylim=(0, 1),
        xlabel="Mean causal-window point count / clean (repeated windows)",
        ylabel="P1 take-equal Macro-F1",
        title="Observed geometry retention by arm; equal take and seed means",
    )
    ax.legend()
    figure(fig, "geometry_retention")
    joined = p1.merge(
        temporal.groupby(["mechanism", "rate", "arm"])[
            ["attainable_coverage", "mean_available_observations"]
        ]
        .mean()
        .reset_index(),
        on=["mechanism", "rate", "arm"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for arm, rows in joined.groupby("arm"):
        axes[0].scatter(rows.attainable_coverage, rows.macro_f1, label=arm)
        axes[1].scatter(rows.mean_available_observations, rows.macro_f1, label=arm)
    axes[0].set(
        xlim=(0, 1.02),
        ylim=(0, 1),
        xlabel="Weighted nonempty-window fraction",
        ylabel="P1 Macro-F1",
        title="Observation availability and recognition",
    )
    axes[1].set(
        xlim=(0, float(joined.mean_available_observations.max()) * 1.05),
        ylim=(0, 1),
        xlabel="Mean available observations per2s window",
        title="Partial observation loss",
    )
    axes[0].legend()
    figure(fig, "availability_recognition")
    perclass = pd.read_csv(REPORT / "PER_CLASS_RESULTS.csv", dtype={"model_seed": str})
    clean_class = (
        perclass[perclass.mechanism == "clean"]
        .set_index(["model", "model_seed", "class"])
        .recall.to_dict()
    )
    perclass["recall_degradation_from_clean"] = [
        clean_class[row["model"], row["model_seed"], row["class"]] - row["recall"]
        for _, row in perclass.iterrows()
    ]
    perclass.to_csv(REPORT / "PER_CLASS_DEGRADATION.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, mechanism in zip(axes, ["independent", "burst"], strict=True):
        for c, name in enumerate(["standing", "walking", "sitting", "lying"]):
            rows = (
                perclass[
                    (perclass.model == "P1")
                    & (perclass.mechanism == mechanism)
                    & (perclass.arm == "C")
                    & (perclass["class"] == c)
                ]
                .groupby("rate")
                .recall.mean()
            )
            ax.plot(rows.index * 100, rows.values, marker="o", label=name)
        ax.set(
            title=mechanism,
            ylim=(0, 1),
            xlim=(0, 50),
            xlabel="Target loss (%)",
            ylabel="Class recall",
        )
    axes[0].legend()
    figure(fig, "per_class_performance")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, mechanism in zip(axes, ["independent", "burst"], strict=True):
        for c, name in enumerate(["standing", "walking", "sitting", "lying"]):
            rows = (
                perclass[
                    (perclass.model == "P1")
                    & (perclass.mechanism == mechanism)
                    & (perclass.arm == "C")
                    & (perclass["class"] == c)
                ]
                .groupby("rate")
                .recall_degradation_from_clean.mean()
            )
            ax.plot(rows.index * 100, rows.values, marker="o", label=name)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set(
            title=mechanism,
            xlim=(0, 50),
            xlabel="Target loss (%)",
            ylabel="Clean recall minus corrupted recall",
        )
    axes[0].legend()
    figure(fig, "per_class_degradation")
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in ["msp", "margin", "entropy", "temperature"]:
        rows = curves[
            (curves.model == "P1")
            & (curves.mechanism == "burst")
            & (curves.rate == 0.5)
            & (curves.arm == "C")
            & (curves.method == method)
        ]
        rows = rows.groupby("coverage").retrospective_risk.mean()
        # Different attainable domains require interpolation within the global shared domain.
        grid = np.linspace(0, domain["minimum"], 101)
        values = []
        selected = curves[
            (curves.model == "P1")
            & (curves.mechanism == "burst")
            & (curves.rate == 0.5)
            & (curves.arm == "C")
            & (curves.method == method)
        ]
        for _, group in selected.groupby(["model_seed", "corruption_seed"]):
            values.append(np.interp(grid, group.coverage, group.retrospective_risk))
        ax.plot(grid, np.nanmean(values, axis=0), label=method)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Weighted coverage",
        ylabel="Selective error risk",
        title="Retrospective P1 risk–coverage:50% burst32,native C",
    )
    ax.legend()
    figure(fig, "risk_coverage")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method, rows in seedmeans[
        (seedmeans.model == "P1")
        & (seedmeans.mechanism == "burst")
        & (seedmeans.rate == 0.5)
        & (seedmeans.arm == "C")
    ].groupby("method"):
        axes[0].plot(rows.calibration_target, rows.coverage, marker="o", label=method)
        axes[1].plot(rows.calibration_target, rows.risk, marker="o", label=method)
    for ax, ylabel in zip(
        axes, ["Actual test coverage", "Operational selective risk"], strict=True
    ):
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Calibration coverage target", ylabel=ylabel)
    axes[0].legend()
    figure(fig, "frozen_threshold_transfer")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, ["nll", "brier", "ece"], strict=True):
        for scaling, rows in transfer[(transfer.model == "P1") & (transfer.arm == "C")].groupby(
            "scaling"
        ):
            for mechanism, group in rows.groupby("mechanism"):
                group = group.sort_values("rate")
                ax.plot(
                    group.rate * 100, group[metric], marker="o", label=scaling + " " + mechanism
                )
        ax.set(xlim=(0, 50), ylim=(0, None), xlabel="Target loss (%)", ylabel=metric.upper())
    axes[0].legend(fontsize=7)
    figure(fig, "calibration_transfer")
    files = [p for p in REPORT.rglob("*") if p.is_file() and p.name != "FILE_MANIFEST_SHA256.txt"]
    files += list((ROOT / "src/lidar_debias/final_benchmark").rglob("*.py"))
    files += list((ROOT / "scripts").glob("*phase_009.py"))
    files += [
        ROOT / "configs/phase_009.yaml",
        ROOT / "docs/decisions/PHASE_009_AUTHORIZATION.md",
        ROOT / "tests/test_final_benchmark_phase009.py",
    ]
    files = sorted(set(files))
    manifest = REPORT / "FILE_MANIFEST_SHA256.txt"
    manifest.write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files)
    )
    files.append(manifest)
    archive = ROOT / "artifacts/phase_009_review.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for p in files:
            zipped.write(p, p.relative_to(ROOT).as_posix())
    archive.with_suffix(".zip.sha256").write_text(f"{sha256_file(archive)}  {archive.name}\n")
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        for line in zipped.read("reports/phase_009/FILE_MANIFEST_SHA256.txt").decode().splitlines():
            expected, name = line.split("  ", 1)
            assert hashlib.sha256(zipped.read(name)).hexdigest() == expected
    print(
        status,
        characterization,
        "Delta:",
        delta,
        "Archive entries:",
        len(files),
        "SHA256:",
        sha256_file(archive),
    )


if __name__ == "__main__":
    main()
