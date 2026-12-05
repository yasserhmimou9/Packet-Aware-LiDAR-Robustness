"""Summarize measured calibration and prepare a sanitized scientific review."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_008"
REPORT = ROOT / "reports/phase_008"


def read(path):
    return json.loads(path.read_text())


def doc(name, text):
    (REPORT / name).write_text(text.strip() + "\n", encoding="utf-8")


def main():
    complete = read(OUT / "calibration_complete.json")
    cache = read(OUT / "cache_complete.json")
    baseline = read(OUT / "historical_baseline.json")
    checkpoints = read(OUT / "historical_checkpoints.local.json")
    for path, expected in (baseline | checkpoints).items():
        assert sha256_file(ROOT / path) == expected, path
    assert cache["takes"] == 33 and complete["audit"]["noncalibration_denied"] == 168
    metas = [read(p) for p in (OUT / "cache").glob("*/index.local.json")]
    checks = [r for m in metas for r in m["checks"]]
    assert len(metas) == 33 and all(m["original_inputs_unchanged"] for m in metas)
    assert all(r["ab_budgets"] and r["bc_mask_identical"] for r in checks)
    compared = [r for r in checks if r["reference_compared"]]
    assert all(r["exact"] for r in compared)
    results = pd.read_csv(REPORT / "CALIBRATION_RESULTS.csv", dtype={"seed": str})
    temperatures = pd.read_csv(REPORT / "TEMPERATURE_PARAMETERS.csv", dtype={"seed": str})
    assert len(temperatures) == 25 and temperatures.temperature.between(0.05, 20).all()
    labels, take_indexes = [], []
    for take_index, meta in enumerate(sorted(metas, key=lambda m: m["take"])):
        labels.extend([meta["label"]] * (7 * meta["anchors"]))
        take_indexes.extend([take_index] * (7 * meta["anchors"]))
    labels, take_indexes = np.array(labels), np.array(take_indexes)
    variation = []
    for row in temperatures.itertuples():
        logits = np.load(OUT / "predictions" / f"{row.model}_{row.seed}.npz")["logits"].astype("f8")
        for scaling, t in [("raw", 1.0), ("temperature", row.temperature)]:
            z = logits / t
            nll = logsumexp(z, axis=1) - z[np.arange(len(z)), labels]
            error = z.argmax(1) != labels
            for metric, values in [("nll", nll), ("classification_error", error)]:
                take_values = np.array([values[take_indexes == i].mean() for i in range(33)])
                variation.append(
                    {
                        "model": row.model,
                        "seed": row.seed,
                        "scaling": scaling,
                        "metric": metric,
                        "mean": take_values.mean(),
                        "recording_sd": take_values.std(ddof=1),
                        "minimum": take_values.min(),
                        "q25": np.quantile(take_values, 0.25),
                        "median": np.median(take_values),
                        "q75": np.quantile(take_values, 0.75),
                        "maximum": take_values.max(),
                    }
                )
    pd.DataFrame(variation).to_csv(REPORT / "RECORDING_VARIATION.csv", index=False)
    thresholds = pd.read_csv(REPORT / "SELECTIVE_THRESHOLDS.csv", dtype={"seed": str})
    curves = pd.read_csv(REPORT / "RISK_COVERAGE_RESULTS.csv", dtype={"seed": str})
    summary = results.groupby(["model", "scaling"])[
        ["nll", "brier", "ece", "empty_frequency"]
    ].mean()
    summary.to_csv(REPORT / "CALIBRATION_AGGREGATES.csv")
    risk = thresholds.groupby(["model", "method", "target"])[["coverage", "risk"]].mean()
    risk.to_csv(REPORT / "SELECTIVE_AGGREGATES.csv")
    aurc = curves.groupby(["model", "seed", "method"])[
        ["aurc", "partial_aurc_shared_domain", "shared_domain_max"]
    ].first()
    aurc.to_csv(REPORT / "AURC_RESULTS.csv")
    protocol_paths = [
        ROOT / "configs/phase_008.yaml",
        REPORT / "FROZEN_MODEL_MANIFEST.json",
        REPORT / "FINAL_BENCHMARK_PROTOCOL.md",
        REPORT / "PRIMARY_ENDPOINT_AMENDMENT.md",
        REPORT / "SELECTIVE_THRESHOLDS.csv",
        REPORT / "TEMPERATURE_PARAMETERS.csv",
        REPORT / "FROZEN_INFERENCE_SPEC.json",
    ]
    protocol_hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in protocol_paths}
    locked_hash = hashlib.sha256(json.dumps(protocol_hashes, sort_keys=True).encode()).hexdigest()
    (REPORT / "FINAL_BENCHMARK_CONFIG_HASH.txt").write_text(locked_hash + "\n")
    (REPORT / "FINAL_BENCHMARK_LOCK.json").write_text(
        json.dumps({"components": protocol_hashes, "composite_sha256": locked_hash}, indent=2)
    )
    p1 = summary.loc["P1"]
    p1raw, p1temp = p1.loc["raw"], p1.loc["temperature"]
    decision = "READY_FOR_LOCKED_FINAL_BENCHMARK"
    doc(
        "SCIENTIFIC_REPOSITIONING.md",
        """# Benchmark-first contribution

Provisional title: Beyond Random Point Dropout: A Packet-Aware Robustness Benchmark
for LiDAR-Based Human Activity Recognition. The contribution is controlled
sensor-aware measurement, not a superior recognition architecture. Investigate
random point versus packet-structured missing geometry, native reconstruction
versus fixed scan membership, corruption-dependent rankings and selective prediction.
V1/V2 negative development findings remain: Phase007 P1=0.823313,P5=0.809610,
P0=0.808520; no conditional end-to-end stage. P1 is fixed from development only.
No novelty from combining known components. Original Trust versus compact GRU-D
is retained as secondary. No new architecture search or recognition retraining.
""",
    )
    doc(
        "CALIBRATION_PIPELINE_VALIDATION.md",
        f"""# Replay validation

33 calibration takes, {complete["windows"]} seven-condition window cases.
Zero-loss reference on all33; positive10/25 reference lexicographic first per
class (8 checks). Actual checked passes: {len(compared)}; compared points:
{sum(r["compared_points"] for r in compared)}. All XYZI,owner provenance,callbacks,
tails and applicable timestamps byte-exact to pinned reference. A/B exact budgets,
B/C common masks,DIFOP retained,zero-loss A/B/C tensors equal. Packet/block/channel
ownership checked by validated driver. All raw inputs verified unchanged per take.
Sampling/normalization unchanged; normalization fitted only on prior training data.
Calibration-specific domain8080201 disjoint from development domains. No burst/50%.
Guard denied168 noncalibration roles, including all test/purged takes. No test data
generated. Frozen weight hashes verified before and after inference. Full numerical
source locks and per-take hashes remain local; only aggregates enter this package.
""",
    )
    doc(
        "STATISTICAL_INTERPRETATION.md",
        """# Statistical interpretation

These are calibration-fit results on33 recordings,not independent evaluation.
Temperature minimizes equal-condition,take-equal NLL. Each condition contributes
1/7; each take1/33; anchors within each take/condition share its weight. No class
rebalancing of calibration. All windows,including unavailable ones,stay in denominators.
Frozen recognition predictions use prior fallback on empty windows. Selective
evaluation always abstains on empty windows. Tied confidence values accepted as
whole groups,so achieved coverage may exceed targets; exact attainability is reported.
At-least-target availability is separately reported. No metadata breaks ties.
Uniform prior has nonidentifiable temperature; deterministic T=1 retained.
Probability clipping1e-30 makes RF zero probabilities finite for log/temperature.
Risk curves use complete tie groups and right-step integration. Shared maximum
coverage equals nonempty weighted mass,same for all methods/models on this input;
partialAURC[0,shared maximum] consequently equals AURC,not an extra improvement.
Three model seeds,five future corruption seeds,overlapping windows and variants
are not independent participants. Recordings/nominal acquisition blocks are grouped.
Only descriptive paired effects/per-class/recording and seed variation are planned.
No superiority,equivalence,population significance,conformal,distribution-free or
finite-sample risk guarantee. Calibration does not establish reliable deployment.
""",
    )
    doc(
        "LIMITATIONS.md",
        """# Limits

Single participant and single room limit generalization. Repeated development
selection can overfit; P1 is not proven to use human geometry exclusively. Earlier
position/order/context diagnostics remain unresolved. Calibration-fit scores are
optimistic for deployment. Mild independent-loss calibration does not establish
severe/burst robustness. Earlier six-take exploratory mechanics are acknowledged;
these mechanisms are not globally unexplored. B/C changes membership,point count,
causal clipping and availability as well as timing; no pure temporal causal claim.
Temperature scaling preserves argmax and can fail to improve calibration/selection.
Tie groups can prevent exact target coverage; always report achieved coverage.
No final-test or purged observations opened. Phase009 not executed or authorized.
""",
    )
    doc(
        "SCIENTIFIC_DECISION.md",
        f"# Scientific decision\n\n{decision}\n\nCalibration completed; "
        "final benchmark remains unexecuted pending scientific approval.",
    )
    doc(
        "HANDOFF.md",
        f"""# Handoff

Outcome: {decision}. Review frozen model manifest,temperatures,thresholds,primary
amendment and composite final benchmark hash. All25 frozen model/seed instances
retained. No recognition updates. Raw caches and predictions remain local. Test32
and purged33 remain inaccessible. Next execution needs explicit scientific approval;
READY is not execution permission. Do not refit models or thresholds on final test.
""",
    )
    examples = risk.loc[("P1", "msp")]
    threshold_text = "\n".join(
        f"- Cible {t:.0%} : couverture moyenne {r.coverage:.4f}, risque {r.risk:.4f}."
        for t, r in examples.iterrows()
    )
    doc(
        "REPORT.md",
        f"""# Phase 008 — Repositionnement et calibration

Décision : **{decision}**.

La contribution devient un benchmark de robustesse sensible aux paquets. P1 est
le modèle principal gelé, retenu exclusivement sur la phase 007. Les résultats
négatifs de V1/V2 sont préservés. Aucun nouvel entraînement de reconnaissance.

Les 33 prises de calibration ont été reconstruites avec les sept conditions
autorisées : propre et A/B/C à 10 % et 25 % de pertes indépendantes. Les {complete["windows"]}
cas de fenêtres conservent tous les ancrages admissibles. Les contrôles de référence
à perte nulle et positive sont exacts ; les budgets A/B et masques B/C sont vérifiés.
Les paquets DIFOP et les données brutes sont conservés.

Les 25 instances modèle/graine couvrent les neuf familles obligatoires ; les trois
graines sont conservées, sans sélection de la meilleure. Poids, normalisation,
politique d'échantillonnage et hyperparamètres restent gelés. Seuls un scalaire de
température et les seuils de confiance sont ajustés par modèle et par graine.

Pour P1, moyenne des trois graines sur la population d'ajustement :

- NLL : {p1raw["nll"]:.6f} avant, {p1temp["nll"]:.6f} après température.
- Brier : {p1raw["brier"]:.6f} avant, {p1temp["brier"]:.6f} après.
- ECE à 15 intervalles fixes : {p1raw["ece"]:.6f} avant, {p1temp["ece"]:.6f} après.

Seuils MSP communs aux conditions inconnues, évalués sur la calibration :

{threshold_text}

Les fenêtres vides entraînent toujours une abstention sélective. Les égalités de
confiance sont traitées par groupes entiers ; la couverture obtenue peut différer
de la cible. Les courbes, AURC, domaines communs et résultats par classe sont fournis.
Ces chiffres sont des résultats d'ajustement, pas une validation indépendante.
La température ne change pas la classe prédite et ne garantit pas un meilleur
classement des confiances. Aucune garantie de risque ou de déploiement fiable.
Pour Random Forest, l'amélioration de NLL s'accompagne d'une hausse du Brier et
de l'ECE : optimiser la NLL n'améliore pas nécessairement chaque autre mesure.

L'amendement principal est horodaté avant tout accès au test : MacroF1(P1,A) moins
MacroF1(P1,C), à 50 % de pertes en rafales de 32 paquets, fenêtres causales de 2 secondes,
avec pondération égale des prises et agrégation des graines préspécifiées. Le futur
benchmark est préparé et verrouillé, mais n'a pas été exécuté. Les 32 prises de test
et les 33 prises purgées restent fermées. Aucune corruption de test ni phase 009.

Les limites de personne et de salle uniques, les raccourcis contextuels possibles
et la portée exploratoire du pilote initial sont maintenus. Les fichiers historiques
et les {len(checkpoints)} checkpoints contrôlés sont inchangés. Tests et Ruff joints.
""",
    )
    acceptance = {
        "decision": decision,
        "calibration_fit_only": True,
        "takes": 33,
        "models": 25,
        "test_observations_accessed": False,
        "purged_accessed": False,
        "recognition_updates": False,
        "test_corruptions_generated": False,
        "phase_009_executed": False,
        "historical_integrity": True,
    }
    (REPORT / "ACCEPTANCE.json").write_text(json.dumps(acceptance, indent=2))
    (REPORT / "RESOURCE_USAGE.json").write_text(
        json.dumps(
            complete
            | {
                "cache_seconds": sum(m["wall_seconds"] for m in metas),
                "cache_bytes": sum(p.stat().st_size for p in (OUT / "cache").rglob("*.npy")),
                "disk_free_bytes": shutil.disk_usage(ROOT).free,
                "cpu_peak": "not sampled",
            },
            indent=2,
        )
    )
    (REPORT / "RUN_PROVENANCE.json").write_text(
        json.dumps(
            {
                "inference_source": read(OUT / "inference_source_lock.json"),
                "cache_gate_sha256": sha256_file(OUT / "cache_gate.local.json"),
                "config_sha256": sha256_file(ROOT / "configs/phase_008.yaml"),
                "historical_files_verified": len(baseline),
                "historical_checkpoints_verified": len(checkpoints),
                "prior_phase007_archive_sha256": sha256_file(
                    ROOT / "artifacts/phase_007_review.zip"
                ),
                "reference_checks": len(compared),
                "compared_points": sum(r["compared_points"] for r in compared),
                "final_benchmark_composite_hash": locked_hash,
            },
            indent=2,
        )
    )
    figures = REPORT / "figures"
    figures.mkdir(exist_ok=True)
    models = list(summary.index.get_level_values(0).unique())
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    for ax, metric in zip(axes, ["nll", "brier", "ece"], strict=True):
        x = np.arange(len(models))
        ax.barh(
            x - 0.18, [summary.loc[(m, "raw"), metric] for m in models], height=0.35, label="Raw"
        )
        ax.barh(
            x + 0.18,
            [summary.loc[(m, "temperature"), metric] for m in models],
            height=0.35,
            label="Temperature",
        )
        ax.set(yticks=x, yticklabels=models, xlabel=metric.upper())
    axes[0].legend()
    fig.suptitle("Calibration-fit metrics only; three-seed means (prior once)")
    fig.tight_layout()
    fig.savefig(figures / "calibration.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in ["msp", "margin", "entropy", "temperature"]:
        subset = curves[(curves.model == "P1") & (curves.method == method)]
        grid = np.linspace(0.001, float(subset.shared_domain_max.min()), 300)
        values = []
        for _, rows in subset.groupby("seed"):
            ids = np.minimum(np.searchsorted(rows.coverage.to_numpy(), grid), len(rows) - 1)
            values.append(rows.risk.to_numpy()[ids])
        ax.plot(grid, np.mean(values, axis=0), label=method)
    ax.set(
        xlabel="Weighted coverage",
        ylabel="Selective error risk",
        title="P1 calibration-fit risk–coverage",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "risk_coverage.png", dpi=160)
    plt.close(fig)
    files = [p for p in REPORT.rglob("*") if p.is_file() and p.name != "FILE_MANIFEST_SHA256.txt"]
    files += list((ROOT / "src/lidar_debias/calibration").glob("*.py"))
    files += list((ROOT / "scripts").glob("*phase_008.py"))
    files += [
        ROOT / name
        for name in [
            "configs/phase_006.yaml",
            "configs/phase_007.yaml",
            "src/lidar_debias/training/models.py",
            "src/lidar_debias/training/data.py",
            "src/lidar_debias/development/models.py",
            "src/lidar_debias/architecture_revision/models.py",
            "src/lidar_debias/architecture_revision/backbone.py",
        ]
    ]
    files += [
        ROOT / "configs/phase_008.yaml",
        ROOT / "docs/decisions/PHASE_008_AUTHORIZATION.md",
        ROOT / "tests/test_calibration_phase008.py",
    ]
    files = sorted(set(files))
    manifest = REPORT / "FILE_MANIFEST_SHA256.txt"
    manifest.write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}\n" for p in files)
    )
    files.append(manifest)
    archive = ROOT / "artifacts/phase_008_review.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for p in files:
            zipped.write(p, p.relative_to(ROOT).as_posix())
    archive.with_suffix(".zip.sha256").write_text(f"{sha256_file(archive)}  {archive.name}\n")
    with zipfile.ZipFile(archive) as zipped:
        assert zipped.testzip() is None
        for line in zipped.read("reports/phase_008/FILE_MANIFEST_SHA256.txt").decode().splitlines():
            expected, name = line.split("  ", 1)
            assert hashlib.sha256(zipped.read(name)).hexdigest() == expected
    print(decision, "Archive:", len(files), "SHA256:", sha256_file(archive))


if __name__ == "__main__":
    main()
