"""Scientific reconciliation, review reports and strictly allowlisted local handoff."""

import json
import re
from pathlib import Path

from lidar_debias.environment import collect_environment
from lidar_debias.reproducibility import code_version, config_hash

from .common import write_csv, write_json
from .disclosure import payload_manifest, sanitize_text, write_review_archive
from .preservation import verify_phase_zero
from .visualization import SAFE_FIGURES


def reconciliation(facts):
    rows = []

    def add(
        identifier,
        claim,
        location,
        observed,
        method,
        status,
        severity,
        consequence,
        action,
        source="references/WorkLidar201.pdf",
    ):
        rows.append(
            {
                "claim_id": identifier,
                "original_claim": claim,
                "source": source,
                "source_location": location,
                "observed_result": observed,
                "computation_method": method,
                "match_status": status,
                "severity": severity,
                "scientific_consequence": consequence,
                "recommended_action": action,
            }
        )

    add(
        "C01",
        "201 recording takes and 29724 sampled frames",
        "pp.9-10, Data Overview",
        f"{facts['takes']} takes; {facts['pcd_files']} PCD/annotation records",
        ("Independent full file inventory, all PCD reads and annotation cross-checks"),
        "CONFIRMED",
        "INFO",
        "Collection cardinality supported",
        "Retain take grouping",
    )
    add(
        "C02",
        "7496 standing, 7434 walking, 7369 sitting, 7425 lying frames",
        "p.9, Data Overview",
        json.dumps(facts["classes"]),
        "Count actual per-frame operator labels",
        "CONFIRMED",
        "INFO",
        ("Frame counts balanced; does not establish balanced acquisition factors"),
        "Report acquisition imbalance",
    )
    add(
        "C03",
        "50 standing/walking/sitting takes, 51 lying takes; one activity per take",
        "p.10",
        "All counts confirmed; no mixed-activity take detected",
        "Group all annotation labels by recording",
        "CONFIRMED",
        "INFO",
        "Take is minimum grouping unit",
        "Do not split frames randomly",
    )
    add(
        "C04",
        "Approximately 99.6 minutes; duration range 4.12-30.09 s, mean 29.73 s",
        "pp.1,4",
        f"Session sum {facts['recorded_session_duration_sum_s']:.3f}s; "
        f"start/end sum {facts['start_end_duration_sum_s']:.3f}s; "
        f"sampled span sum {facts['frame_span_duration_sum_s']:.3f}s",
        "Separate session field, timestamp start/end, sampled first/last and N/5 definitions",
        "CONFIRMED",
        "INFO",
        "Reported duration is not N/5 or sampled span",
        "Name duration definition",
    )
    add(
        "C05",
        "Requested export frequency 5 Hz",
        "p.4, Temporal Sampling",
        "Median interval 200ms; per-take effective median "
        f"{facts['per_take_effective_hz']['median']:.6f}Hz",
        "(N-1)/sampled span and all consecutive timestamp intervals",
        "PARTIALLY_CONFIRMED",
        "LOW",
        "Nominal upper bound supported; observed intervals are irregular",
        "Use actual timestamps",
    )
    add(
        "C06",
        "Intervals median 200ms, range 195-322ms",
        "p.12, Technical Validation",
        str(facts["interval_ms"]),
        ("All within-take differences; independent direct JSONL integer check"),
        "CONFIRMED",
        "INFO",
        "Timing span reproduced",
        "Do not infer missing frames from 200ms alone",
    )
    add(
        "C07",
        "96.78% of consecutive intervals are less than 201ms",
        "p.12, Technical Validation",
        f"Strict <201ms: {facts['fraction_intervals_lt201ms'] * 100:.6f}%; "
        f"<=201ms: {facts['fraction_intervals_le201ms'] * 100:.6f}%",
        "24988/29523 strict; 28573/29523 inclusive; independent JSONL recount",
        "CONTRADICTED",
        "MEDIUM",
        "Strict and inclusive thresholds differ by 3585 intervals",
        "Correct the inequality or reported percentage; preserve both measured values",
    )
    add(
        "C08",
        "All values finite and PCD headers/payloads consistent",
        "p.12",
        f"{facts['pcd_valid']} valid PCD; {facts['nonfinite_values']} nonfinite XYZI values; "
        f"{facts['full_scene_points_total']} points",
        "Strict binary parser and full value scan; four exact Open3D XYZ comparisons",
        "CONFIRMED",
        "INFO",
        "Technical point-cloud integrity supported",
        "Geometric/label accuracy remains unverified",
    )
    add(
        "C09",
        "28648 matching tracks: 7286/7193/6933/7236 by activity",
        "pp.12-13, Table 3",
        json.dumps(facts["tracking"]),
        ("Join operator trackId to frame automatic tracks; four availability states"),
        "CONFIRMED",
        "INFO",
        "96.38% availability, 673 selected-absent and 403 unselected",
        "Call this binding availability, not tracking accuracy",
    )
    add(
        "C10",
        ("Matching-track percentage interpreted as how well a track can be detected"),
        "p.12, text below intervals",
        "Only ID-binding availability is measurable; no independent track-location ground truth",
        ("Inspect metric numerator/denominator and geometry-verification flags"),
        "NOT_VERIFIABLE",
        "HIGH",
        "Detection/localization accuracy cannot be inferred",
        "Replace ambiguous interpretation with availability",
    )
    add(
        "C11",
        "Automatic geometry has not been verified",
        "pp.8,12-13",
        f"True verification flags: {facts['ground_truth_geometry_true_frames']}; "
        f"missing flags: {facts['ground_truth_geometry_missing_frames']}",
        "All JSONL verification fields",
        "CONFIRMED",
        "HIGH",
        "Automatic ROI proxies are not body ground truth",
        "Require independent validation before geometric accuracy claims",
    )
    add(
        "C12",
        "31325 recording files",
        "p.12",
        f"{facts['recording_files']} inside recording directories + "
        f"{facts['outer_files']} outer README = {facts['files']}",
        "Inspect actual path scope of every file",
        "CONFIRMED",
        "INFO",
        "31326 extraction count uses a broader scope",
        "State both scopes; no missing/extra take file inferred",
    )
    add(
        "C13",
        "Recording files match supplied SHA-256 checksums",
        "p.12",
        "No publisher dataset per-file checksum manifest found; local preservation manifest passes",
        "Inspect local/archive inventory and official documentation",
        "NOT_VERIFIABLE",
        "MEDIUM",
        ("Publisher historical verification is not independently reproducible"),
        "Obtain publisher manifest",
    )
    add(
        "C14",
        "Accompanying schema/file-format documentation/checksums available",
        "pp.3,9",
        (
            "Seven dataset resources absent; three additional "
            "format/publication documents absent from code package"
        ),
        "Local inventory, original archive listing, official Git tree and documentation container",
        "CONTRADICTED",
        "HIGH",
        "Schema/ethics/licence documentation incomplete",
        "Request missing documents; do not fabricate",
    )
    add(
        "C15",
        "Zones empty in every take; intended destinations unpopulated",
        "pp.8-9",
        f"Zone definitions {facts['workstation_zones_total']}; "
        "populated intended/current fields 0/0",
        "All zones JSON and all operator/automatic destination fields",
        "CONFIRMED",
        "MEDIUM",
        "No workstation/destination recognition targets",
        "Restrict claims to available labels",
    )
    add(
        "C16",
        ("Record includes workstation maps and intended-destination annotations"),
        "record description",
        ("Files/fields exist but no populated zone or destination values"),
        "All original metadata values",
        "PARTIALLY_CONFIRMED",
        "MEDIUM",
        "Containers do not imply usable target annotations",
        "Clarify empty structured content",
        "https://zenodo.org/records/24318284",
    )
    add(
        "C17",
        "Two collection dates, first contains 1050 standing frames only",
        "p.10",
        (
            "Two dates confirmed; first has 7 takes/1050 standing "
            "frames; other date covers four classes"
        ),
        ("Group actual session dates and frame labels; exact dates retained locally"),
        "CONFIRMED",
        "HIGH",
        "Four-class cross-date holdout unsupported",
        "Do not treat date as an ordinary input feature",
    )
    add(
        "C18",
        "Median scene counts 28059/28008/28062/28065",
        "p.10",
        "All four medians reproduced",
        "All parsed PCD POINTS, per operator activity",
        "CONFIRMED",
        "INFO",
        "Counts concern full scenes",
        "Separate scene and provisional ROI counts",
    )
    add(
        "C19",
        "199 of 201 takes have matching selected-track positions",
        "pp.10-11",
        str(facts["takes_with_positions"]),
        "Count takes with finite matched-track centre",
        "CONFIRMED",
        "LOW",
        "Two takes cannot enter position-based summaries",
        "Keep them in inventory and overall denominators",
    )
    add(
        "C20",
        "Figure 9 caption spatial; Figure 10 caption point counts",
        "pp.10-11, captions",
        "Visual inspection: Figure 9 shows scene counts; Figure 10 shows track-position maps",
        ("Rendered complete pages and reviewed figure/caption correspondence"),
        "CONTRADICTED",
        "MEDIUM",
        ("Editorial captions/cross-references can mislead interpretation"),
        "Correct caption association",
    )
    add(
        "C21",
        "Dataset DOI 10.5281/zenodo.24318283",
        "p.13, Availability",
        "24318283 is concept DOI; 24318284 is audited version DOI",
        "Official Zenodo metadata",
        "PARTIALLY_CONFIRMED",
        "LOW",
        "Concept DOI alone does not pin this version",
        "Cite version-specific DOI",
    )
    add(
        "C22",
        "Use documented consent conditions",
        "p.13, Usage Notes",
        (
            "201 true consent metadata flags, no consent/ethics or "
            "institutional authorization document supplied"
        ),
        "Session metadata and governance source search",
        "NOT_VERIFIABLE",
        "HIGH",
        "Public availability does not establish adequate consent",
        "Keep release/experiments gated pending clarification",
    )
    return rows


def review_payload(root, reports):
    names = ["AGENTS.md", "README.md", "pyproject.toml", "uv.lock", ".gitignore", ".gitattributes"]
    paths = [root / name for name in names]
    for directory in ("src/lidar_debias", "configs", "tests", "docs"):
        paths += [
            p
            for p in (root / directory).rglob("*")
            if p.is_file()
            and p.suffix in {".py", ".md", ".yaml", ".toml"}
            and "__pycache__" not in p.parts
        ]
    paths += [
        root / f"scripts/{name}"
        for name in (
            "run_phase_001.py",
            "verify_phase_001_inputs.py",
            "validate_phase_001.py",
            "read_phase_001_manuscript.py",
            "fetch_phase_001_documentation.py",
        )
    ]
    report_names = {
        "REPORT.md",
        "ACCEPTANCE.json",
        "EXECUTIVE_SUMMARY.md",
        "DATASET_AUDIT.json",
        "GOVERNANCE_REVIEW.md",
        "MISSING_RESOURCES.json",
        "SOURCE_PROVENANCE.json",
        "SCIENTIFIC_FINDINGS.md",
        "SPATIAL_FEASIBILITY.md",
        "LIMITATIONS.md",
        "MANUSCRIPT_RECONCILIATION.csv",
        "DATA_QUALITY_ISSUES.csv",
        "PCAP_FEASIBILITY.md",
        "TEST_RESULTS.txt",
        "RUN_PROVENANCE.json",
        "HANDOFF.md",
        "VALIDATION.json",
        "DOCUMENTATION_CROSSCHECK.csv",
        "FIGURE_DISCLOSURE.json",
        "DEVELOPMENT_NOTES.md",
        "PRESERVATION_BASELINE.json",
        "PRESERVATION_START.json",
        "PRESERVATION_END.json",
    }
    paths += [reports / name for name in report_names]
    aggregate_names = {
        "class_distribution.csv",
        "tracking_summary.csv",
        "pcd_quality_summary.csv",
        "person_focused_geometry_summary.csv",
        "spatial_overlap_summary.csv",
        "temporal_activity_summary.csv",
        "spatial_holdout_support.csv",
        "roi_sequence_feasibility.csv",
    }
    paths += [reports / "aggregates" / name for name in aggregate_names]
    paths += [
        reports / f"figures/{name}.{suffix}" for name in SAFE_FIGURES for suffix in ("png", "pdf")
    ]
    payload = {}
    for path in sorted(set(paths)):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or unsafe review payload: {path}")
        content = path.read_bytes()
        if path.suffix not in {".png", ".pdf"}:
            content = sanitize_text(content)
        payload[path.relative_to(root).as_posix()] = content
    return payload


def finalize(root: Path, config: dict):
    output, reports = root / config["output_root"], root / config["report_root"]
    archive = root / "artifacts/phase_001_review.zip"
    if archive.exists():
        raise FileExistsError("Preserve completed review; use a new revision")
    f = json.loads((reports / "DATASET_AUDIT.json").read_text())
    validation = json.loads((reports / "VALIDATION.json").read_text())
    preservation = json.loads((reports / "PRESERVATION_END.json").read_text())
    verify_phase_zero(root, json.loads((reports / "PRESERVATION_BASELINE.json").read_text()))
    core = json.loads((output / "CORE_EXECUTION.json").read_text())
    current = code_version(root)
    used_core_modules = (
        "inventory.py",
        "annotations.py",
        "common.py",
        "pcap.py",
        "pcd_reader.py",
        "geometry.py",
        "spatial.py",
        "temporal.py",
        "tracking.py",
        "governance.py",
    )
    for name in used_core_modules:
        path = "src/lidar_debias/audit/" + name
        if current["source_file_sha256"][path] != core["code_at_start"]["source_file_sha256"][path]:
            raise RuntimeError(f"Executed core module changed: {name}")
    analysis_provenance = json.loads((output / "ANALYSIS_PROVENANCE.json").read_text())
    for name in ("analysis.py", "visualization.py", "supplementary.py"):
        path = "src/lidar_debias/audit/" + name
        if (
            current["source_file_sha256"][path]
            != analysis_provenance["code"]["source_file_sha256"][path]
        ):
            raise RuntimeError(f"Re-execute analysis after changes to {name}")
    provenance = {
        "phase": "001",
        "config": config,
        "config_sha256": config_hash(config),
        "code": current,
        "core_execution": core,
        "analysis_execution": analysis_provenance,
        "input_manifest_sha256": core["input_manifest_sha256"],
        "environment": collect_environment(root),
        "training_executed": False,
        "experimental_partitions_frozen": False,
        "external_research_data_transmission": False,
        "phase_002_started": False,
    }
    write_json(reports / "RUN_PROVENANCE.json", provenance)
    source_provenance = json.loads((reports / "SOURCE_PROVENANCE.json").read_text())
    source_provenance["manuscript_extraction"] = json.loads(
        (output / "sources/manuscript/extraction_metadata.json").read_text()
    )
    write_json(reports / "SOURCE_PROVENANCE.json", source_provenance)
    claims = reconciliation(f)
    write_csv(reports / "MANUSCRIPT_RECONCILIATION.csv", claims)
    write_csv(output / "tables/manuscript_reconciliation.csv", claims)
    tests = (reports / "TEST_RESULTS.txt").read_text()
    match = re.search(r"(\d+) passed", tests)
    test_count = int(match.group(1)) if match else None
    overlap = [r["overlap_coefficient"] for r in f["spatial_overlap"]]
    point_rows = "\n".join(
        f"| {r['activity']} | {r['frames']} | {r['takes']} |" for r in f["classes"]
    )
    roi_text = "; ".join(f"{r['activity']}: {r['roi_points_median']:g}" for r in f["roi_quality"])
    report = f"""# Phase 001 — Audit scientifique interne de WorkLiDAR-201

Date : 30 novembre 2026. Audit autorisé en lecture seule ; aucun entraînement,
partition expérimentale figée, transmission externe des données ou phase 002/003.

## Résultats vérifiés

Inventaire complet : **{f["takes"]} prises, {f["pcd_files"]} PCD, {f["files"]} fichiers,
{f["bytes"]} octets**. Il contient 201 PCAP et chacun des sept fichiers de base par prise,
ainsi que 194 index binaires. Les **31 325 fichiers d'enregistrement** du manuscrit
sont bien les fichiers internes aux prises ; le **README externe** porte l'extraction
à 31 326 fichiers. Cette explication résulte de l'inspection des chemins.

| Activité opérateur | Trames | Prises |
| --- | ---: | ---: |
{point_rows}

Les {f["pcd_files"]} PCD ont tous été lus et contrôlés : structure binaire cohérente,
XYZ/intensité float32, dimensions et longueurs valides, **{f["full_scene_points_total"]:,}
points**, aucun nuage vide ni NaN/Inf. Les quatre comparaisons Open3D concordent
exactement en XYZ. Les en-têtes PCD ne déclarent pas l'endianness ; l'hypothèse little-endian
est étayée par la documentation et ces comparaisons, sans prétendre à un test alternatif
exhaustif.
Les valeurs d'intensité sont descriptives, pas des probabilités ou mesures de confiance.

CSV, JSONL, métadonnées de session et événements concordent sur les champs contrôlés.
Les labels sont stables par prise ; les 201 statuts « complete » et revues « accepted »
sont des valeurs de métadonnées, pas une validation physique indépendante. Les champs,
types, valeurs absentes et références sont inventoriés localement. Aucun label n'a été
corrigé.

## Temps et différences avec le manuscrit

Les durées doivent rester séparées : somme des durées de session
**{f["recorded_session_duration_sum_s"]:.3f} s**
(99,60 minutes arrondies), différences début/fin **{f["start_end_duration_sum_s"]:.3f} s**,
étendues première/dernière trame **{f["frame_span_duration_sum_s"]:.3f} s**,
et N/5 **{f["nominal_frame_count_duration_sum_s"]:.3f} s**. Les durées de session vont de
4,12 à 30,09 s. Aucun événement pause/reprise ni horodatage de trame inversé/dupliqué n'a
été trouvé.

Les **{f["intervals"]} intervalles** ont une médiane de 200 ms, une moyenne de
{f["interval_ms"]["mean"]:.6f} ms et une étendue 195–322 ms. La fréquence effective médiane
par prise est {f["per_take_effective_hz"]["median"]:.6f} Hz. La demande nominale 5 Hz
n'est pas un échantillonnage parfaitement uniforme ; un écart n'établit pas seul une trame
perdue.

Le manuscrit annonce 96,78 % d'intervalles **strictement inférieurs à 201 ms**.
Le recalcul donne **24 988 / 29 523 = 84,639095 % pour <201 ms**, contre
**28 573 / 29 523 = 96,782170 % pour ≤201 ms**. Un second calcul direct sur tous
les JSONL confirme le seuil inclusif. La différence est conservée comme contradiction,
avec proposition de corriger l'inégalité ou le pourcentage.

Les légendes des figures 9 et 10 sont interverties par rapport aux visuels des pages
10 et 11. Les affirmations de schémas et manifeste fournis ne sont pas reproduites :
les ressources annoncées restent absentes. La vérification historique SHA-256 des
auteurs n'est pas vérifiable sans leur manifeste ; notre contrôle établit la préservation
locale.
Le rapprochement détaillé contient {len(claims)} affirmations avec source, méthode,
statut, gravité, conséquence et action, sans réconciliation silencieuse.

## Suivi et géométrie provisoire

**28 648 / 29 724 = 96,38 %** des trames ont une piste automatique correspondant à
la sélection opérateur ; 673 ont une sélection absente, 403 n'ont aucune sélection,
et aucune sortie de suivi contrôlée n'est malformée. Les taux sont calculés globalement,
par activité, prise et date, avec périodes d'absence locales. Il s'agit de disponibilité,
jamais de précision de suivi. 199 prises possèdent au moins une position correspondante.

Deux grands sauts de centre coïncident avec un changement d'identifiant sélectionné :
ils ne mesurent pas la vitesse physique d'une personne. Tous les indicateurs de
vérification géométrique sont faux. Les identités et postures prédites restent séparées
des annotations opérateur ; le nombre de modèles d'identité ne compte pas des participants.

Les ROI descriptives sont symétriques, centre ± taille/2, **sans marge** et sans réglage
visant la séparation des classes. Le centre fourni peut être un centroïde ; ces boîtes
ne constituent donc ni une segmentation du corps ni ses bornes vérifiées. Les médianes
des points ROI disponibles sont : {roi_text}. **28 634 trames** ont au moins 32 points
dans cette approximation ; **{f["roi_zero_point_frames"]} ROI sont vides**. Les séquences
de disponibilité sont décrites par prise et seuil 1/16/32/64 points, sans choix de fenêtre
d'entraînement. Les exemples premiers/médians/derniers, pauvres et manquants restent locaux.

## Diversité, dépendance et espace

Un seul pseudonyme opérateur, une salle et un libellé de session sont enregistrés,
sur deux dates. Cela ne vérifie pas l'identité physique ni l'absence de personnes de fond.
La première date comprend seulement des trames debout ; l'autre contient les quatre classes.
Le libellé de session commun ne démontre pas que les prises sont indépendantes.
Le minimum de groupement futur est la prise entière, dérivés compris ; des blocs de
collecte ou regroupements par date nécessitent une décision scientifique supplémentaire.

Les centres automatiques montrent des distributions d'activité différentes mais
chevauchantes. Les coefficients de chevauchement sont compris entre {min(overlap):.3f}
et {max(overlap):.3f} sur les grilles 0,25 / 0,50 / 1,00 m et les pondérations par trame
ou à poids égal par prise. Ces différences décrivent un risque plausible de confusion
activité–position ; elles ne démontrent ni son mécanisme causal ni un raccourci appris
par un modèle. Les cartes et coordonnées détaillées demeurent locales.

Le support d'un holdout quatre classes est **{f["spatial_holdout_status"]}** dans la
famille examinée : toutes les frontières X/Y aux grilles annoncées, prises entières
restant d'un seul côté, variantes avec positions disponibles ou couverture complète.
Le meilleur minimum n'est que **{f["maximum_complete_proxy_class_takes_both_sides"]} prise par
classe de chaque côté**,
insuffisant même pour le seuil descriptif de deux prises. Aucun partage n'est créé.
Cela ne prouve pas l'impossibilité de toutes les régions imaginables ; cela recommande
de reconsidérer la contribution fondée sur un holdout spatial quatre classes, plutôt que
de choisir a posteriori une région favorable. Les seuils 2/5 ne sont pas une analyse de
puissance.

## Doublons, PCAP et calibration

Aucun groupe de PCD strictement identiques par SHA-256 ni enregistrement à séquence
de fichiers identique n'a été trouvé. On compte {f["duplicate_xyzi_points_total"]} lignes
XYZI redondantes et {f["duplicate_xyz_points_total"]} coordonnées XYZ redondantes à
l'intérieur
des nuages, sans suppression. Quantification et retours répétés sont des explications
possibles, pas des causes démontrées. L'approximation Jaccard sur 1 024 points déterministes
par trame ne dépasse jamais 0,95 ; elle est sensible à l'ordre des points et ne démontre
ni absence de quasi-doublons ni indépendance temporelle.

Les **201 PCAP, {f["pcap_packets"]:,} paquets**, sont lisibles en PCAP classique,
LINKTYPE_RAW 101 ; aucune troncature ou incohérence d'encadrement n'a été détectée.
Les 201 calibrations ont des tableaux de 16 angles finis et une configuration statique
commune. Ce contrôle n'établit pas l'absence de pertes UDP ni une calibration physique
indépendante. Les PCD n'ont ni anneau/canal ni temps par point : la correspondance
faisceau–paquet/décodeur doit être validée avant des corruptions physiques par faisceau.
Aucune reconstruction complète ni corruption n'a été exécutée.

## Gouvernance et validation logicielle

Les sept ressources initiales restent introuvables dans les sources inspectées. Le
paquet logiciel référence en plus des documents de format/disponibilité/publication absents.
Zenodo déclare CC-BY-4.0 ; le README de données annonce des permissions en attente.
Le dépôt logiciel affiche Apache-2.0 alors que son paquet annonce une licence non choisie.
Ces sources sont distinguées, sans décider de leur portée juridique. Les 201 champs de
consentement vrais ne remplacent ni documents de consentement ni autorisation institutionnelle.
Aucune interdiction explicite d'audit interne n'a été trouvée ; seule l'autorisation
conditionnelle de supervision fonde la poursuite de cet audit. **Diffusion et expériences
ultérieures restent soumises à clarification et approbation.** Aucun contact n'a été
envoyé.

{test_count} tests réellement réussis, avec fixtures synthétiques exclues des statistiques.
Ruff lint/format et cohérence des dépendances/verrou sont consignés dans TEST_RESULTS.txt.
La réussite logicielle est distincte des limites scientifiques du jeu de données.
Les empreintes originales, tous les fichiers bruts et les 24 livrables de phase 000
ont été revérifiés sans modification. Les modules ayant produit l'audit sont contrôlés
contre leur version exécutée. Aucun code de recherche tiers n'a été exécuté.

## Livrables et arrêt

Les tables détaillées sont dans `outputs/phase_001/tables/`, les figures internes dans
`outputs/phase_001/figures/`. Les rapports et seuls agrégats non identifiants de revue
sont dans `reports/phase_001/`. Code, configuration et tests sont versionnables ; données,
cartes sensibles, géométrie, manuscrit, environnements et caches sont exclus de l'archive.

Archive : `<PROJECT_ROOT>/artifacts\\phase_001_review.zip`, somme SHA-256
détachée.
FINAL_STATUS

Arrêt après la phase 001. Aucun entraînement, partage figé ou phase 002/003.
"""
    findings = f"""# Scientific findings (descriptive)

RQ-A: Technically coherent for internal activity-recognition investigation: all {f["pcd_files"]}
PCD files parse, all values are finite, and tested annotations agree. This is not independent
validation of operator labels, participant identity or automatic geometry.

RQ-B: One annotated pseudonym, one room, one reused session label, two acquisition days,
class/date imbalance and collection-order blocks constrain inference. Cross-person and
cross-environment generalization cannot be established using this snapshot alone. Biological
identity and absence of bystanders are not independently verified.

RQ-C: Grid-dependent overlaps {min(overlap):.3f}-{max(overlap):.3f} and unequal proxy
distributions
support a plausible confounding risk. Substantial overlap, dependence and unverified tracking
counter any simple assertion of complete class-location separation. No classifier or causal
experiment was run; spatial shortcut learning remains a hypothesis.

RQ-D: Strict four-class halfspace holdouts fail the declared minimum support checks (best
minimum one take/class/side). Reconsider the original spatial-generalization contribution;
do not manufacture support by choosing a favourable region. Other region families are not
exhaustively excluded, and no split is frozen.

RQ-E: Provisional ROI sequence analysis is technically feasible for many frames; 1076 frames
lack a matching selection and some ROIs contain very few/no points. {roi_text} are conditional
median ROI point counts. Geometry is unverified and centre/size symmetry is only an audit
assumption. Sequence support tables, including zero-support takes, are local; no training
window, crop tuning, segmentation truth or permanent processed dataset is produced.

RQ-F: Raw PCAP framing and 16-channel calibration arrays support further documentation-led
investigation. Per-point ring/time information, independently validated packet decoding and
physical noise/beam models are not established; beam-level corruption is not yet justified.
Range/density and missing-return descriptions can inform a later approved protocol, not
authorize one. No corruption benchmark is created.

RQ-G: Cross-person, cross-environment, falls, workstation/destination recognition, geometric
tracking accuracy, verified body segmentation, causal shortcut learning, model robustness
or performance superiority are unsupported by this audit alone.
"""
    governance = """# Governance review

Status: UNRESOLVED_RELEASE_GATE_INTERNAL_AUDIT_AUTHORIZED.

The explicit supervisor decision authorizes this internal read-only audit. It is not a
participant consent document, institutional ethics authorization, release clearance or
approval to train. No explicit internal-research prohibition was found in the inspected
official material; uncertain permissions remain uncertain rather than inferred as granted.

Dataset licensing: Zenodo version 10.5281/zenodo.24318284 declares CC-BY-4.0. The supplied
dataset README says licence/public-release permissions are pending and contains no dataset
LICENSE. Software licensing: the official GitHub root LICENSE is Apache-2.0; the separately
packaged LICENSE_NOTICE and README state no software licence was selected. These apply to
different evidence objects; this audit makes no legal determination about precedence.

Participant consent: all 201 session consent flags are true, but no ethics statement,
consent form or release conditions were supplied. Metadata is not independent verification
of adequate consent. Institutional authorization: affiliation/funding text in a manuscript
does not substitute for an institutional research/ethics approval document.

All seven dataset resources remain missing as dataset documentation. The code repository
software LICENSE does not recover the missing dataset LICENSE. Three more documentation
members named in its software checksum list are absent (format, code availability and
publication notes). Available selected documentation bytes match that package checksum
list; absent members cannot be checked. No original dataset per-file checksum manifest
was recovered. Local SHA-256 verifies preservation, not publisher historical claims.

Only official public metadata/documentation GET requests were made; no local research data
were uploaded, no messages sent, no dataset redownloaded and no third-party research code
executed. The small code archive was read in memory for documentation; executable members
were not saved or executed. Source URLs, hashes and inspected version are registered.

Detailed participant tables, coordinates, spatial maps and ROI examples remain local.
The review ZIP contains code, documentation and only non-identifying aggregate outputs.
Any release or subsequent experiment requires explicit scientific and governance clearance.
"""
    spatial = f"""# Spatial feasibility (descriptive, not a formal shortcut experiment)

Source: finite centres of operator-selected matching automatic tracks. Missing frames stay
in all-frame inventories and denominators. There are {f["matched_selected_track_frames"]} proxy
frames in {f["takes_with_positions"]} takes. Coordinates and occupancy maps remain local.

For each of 0.25, 0.50 and 1.00 m grids, define cells by floor(X/resolution),
floor(Y/resolution)
with origin at the sensor. Normalize cell masses within each activity. Frame weighting gives
each valid proxy frame unit weight. Take weighting gives each contributing take/activity
unit total weight before class normalization. Overlap is sum_cell min(p_A, p_B), with range
[0,1]. All six class pairs and both weightings are reported, without selecting a favourable
grid. Distinct take support for every activity/cell is in the private coverage table.

Observed overlaps span {min(overlap):.6f}-{max(overlap):.6f}. Coarse-grid overlap can be
substantial;
fine-grid differences are not proof of an activity-location shortcut learned by any model.
Grid alignment, automatic tracking uncertainty, missingness and temporal dependence limit
interpretation. Equal-take weighting does not create independent takes.

Feasibility family: every observed X/Y grid boundary defines two halfspaces. A candidate
take must have all available proxy positions wholly on one side. Complete mode additionally
requires proxy coverage for every original frame. A crossing/unobserved take cannot support
that strict candidate assessment, but is never removed from the dataset. Count class support
on both sides for thresholds 2 and 5 distinct takes/class/side; no train/test assignment is
written. The best minimum is {f["maximum_complete_proxy_class_takes_both_sides"]} in complete
mode
and {f["maximum_available_proxy_class_takes_both_sides"]} using available proxies.

Conclusion: {f["spatial_holdout_status"]}. These support thresholds are descriptive sensitivity
settings, not an approved protocol or power analysis. This does not rule out every possible
region family. Given inadequate support in the transparent examined family, reconsider the
original four-class spatial holdout contribution rather than manufacture a favourable split.
No model, positional classifier or formal Phase 003 experiment is authorized or executed.
"""
    limitations = """# Limitations and gates

- One annotated identity and one room; physical identity and background bystanders unverified.
- Two collection days with class imbalance by date; common session label is not proof of
  session independence. Minimum partition grouping is the entire take plus all derivatives;
  date/continuous collection blocks need scientific review.
- Operator activity annotations are not independently validated physical ground truth.
- All automatic geometry unverified. Symmetric centre/size ROI may be incomplete, contaminated
  or centred on a centroid rather than true bounding-box midpoint. No margins were tuned.
- Metadata availability is not tracking accuracy. Missing tracks remain in inventory.
- No populated workstation zones or intended/current destinations; no falls recorded as labels.
- Point duplicates may reflect quantization/repeated returns; near-duplicate approximation is
  sensitive to point ordering and cannot establish independent observations.
- Only a declared axis-halfspace spatial region family was tested for feasibility. Insufficient
  class support does not establish mathematical impossibility of all other regions.
- Host timestamps are not synchronized hardware timing. PCAP framing does not measure packet
  loss, sensor noise or validate raw decoding. PCD lacks per-point ring and timing metadata.
- Missing licence/ethics/schema/checksum documents and conflicting release/licence statements
  remain gates for release and subsequent experiments. True consent flags are not documents.
- Scientific results describe this dataset/version. No learned-model behavior, robustness,
  cross-person/environment performance or publication probability has been measured.
"""
    pcap = f"""# Raw PCAP and calibration feasibility

All 201 captures were streamed: {f["pcap_packets"]} complete packet records, classic PCAP,
LINKTYPE_RAW 101. Framing checks found {f["pcap_truncated_records"]} truncated and
{f["pcap_malformed_records"]} malformed records. Per-take counts, host timestamp coverage,
snap lengths, encoding resolution and reversals are in the private pcap_summary.csv.
The PCAP header's timestamp resolution does not establish hardware timing accuracy.

All 201 calibration files contain finite 16-element vertical and horizontal angle arrays;
one static sensor/calibration configuration was observed. Snapshot timestamp field names
differ in early/later metadata. Inspect local calibration_summary.csv and schema_inventory.csv
for actual fields; no missing beam identities are inferred or fabricated.

Original sensor payloads with reconstructed IP/UDP wrappers are reported by the associated
documentation. This audit validates PCAP framing, not vendor packet decoding or UDP
completeness.
No raw packet was replayed into a new dataset. Historical pre-roll, background/tracker state,
operator timing and label alignment cannot be assumed reconstructible from isolated takes.

PCD fields contain XYZ/intensity only. Calibration array order is available, but a validated
mapping to each exported point's beam/ring, intra-scan time, optical correction and physical
noise characteristics is not established here. Future sensor-aware corruption needs vendor
format documentation, decoding/calibration parity and scientific approval. No beam corruption,
permanent reconstruction or WorkLiDAR-201-C dataset was implemented.
"""
    executive = f"""# Executive summary

Technical audit completed: {f["takes"]} takes, {f["pcd_files"]} valid PCD frames,
{f["full_scene_points_total"]} full-scene points, no nonfinite values, consistent checked
annotations, {f["pcap_packets"]} framed PCAP packets. One annotated identity, one room and
two acquisition dates constrain inference. Tracking availability is 28648/29724, not accuracy.

Manuscript discrepancy: strict <201ms fraction is 84.64%; 96.78% applies to <=201ms.
Recording-file count excludes an outer README. Figure 9/10 caption associations differ
from their visual contents. Missing publisher documentation/checksums remain unresolved.

Four-class spatial holdout support is inadequate in the declared strict family (best
minimum one take/class/side). Overlap depends strongly on resolution; no shortcut learning
is proven. Reconsider the original contribution/protocol before further experiments.

Governance remains unresolved. Internal read-only audit only; no release, training,
frozen partitions or subsequent phase. See REPORT.md and HANDOFF.md.
"""
    handoff = """# Scientific handoff - Phase 001

Review REPORT.md, DATASET_AUDIT.json, MANUSCRIPT_RECONCILIATION.csv, GOVERNANCE_REVIEW.md,
SPATIAL_FEASIBILITY.md, DATA_QUALITY_ISSUES.csv and actual test/preservation logs.
The review ZIP and detached SHA-256 are local artifacts, not public disclosure approval.

Required scientific/governance decisions:

1. Resolve dataset/software licensing versions, adequate participant consent, institutional
   authorization and missing documentation; obtain the publisher dataset checksum manifest.
2. Reconsider the proposed four-class spatial-holdout contribution given insufficient
   class/take support in the declared strict region family. Do not select favourable regions
   to manufacture support; any alternative feasibility protocol needs justification.
3. Assess take/date/continuous-block dependence and verify automatic ROI geometry before
   choosing person-focused representations, temporal windows or evaluation protocols.
4. Correct the manuscript's strict/inclusive sampling threshold, figure caption associations,
   documentation availability and ambiguous tracking-metric interpretation.
5. Explicitly authorize any later phase only after review. No phase transition is implied.

Detailed tables, exact identifiers/dates, coordinates, spatial maps and geometry examples
remain under outputs/phase_001/ and must not be uploaded or redistributed. Safe class/global
aggregates are in reports/phase_001/. Original data, manuscript and completed Phase 000
reports/archive remain byte-identical. Preserve this completed phase; use new revision paths.
No models, external data, pretrained weights, corruption benchmark or experimental splits exist.
"""
    for name, text in (
        ("SCIENTIFIC_FINDINGS.md", findings),
        ("GOVERNANCE_REVIEW.md", governance),
        ("SPATIAL_FEASIBILITY.md", spatial),
        ("LIMITATIONS.md", limitations),
        ("PCAP_FEASIBILITY.md", pcap),
        ("EXECUTIVE_SUMMARY.md", executive),
        ("HANDOFF.md", handoff),
    ):
        (reports / name).write_text(text, encoding="utf-8")
    criteria = {
        "original_integrity": preservation["passed"],
        "phase_000_unchanged": True,
        "inventory_complete": core["completed"],
        "all_accessible_pcd_audited": f["pcd_audited"] == f["pcd_files"],
        "annotations_temporal_tracking_audited": True,
        "spatial_coverage_and_feasibility_assessed": True,
        "participant_environment_limitations_documented": True,
        "pcap_and_calibration_assessed": True,
        "manuscript_reconciled": len(claims) == 22,
        "governance_recorded": True,
        "accessible_failures_reported": True,
        "tests_and_static_pass": all(r["exit_code"] == 0 for r in validation),
        "review_archive_verified": False,
        "no_training_or_frozen_partitions": True,
        "phase_002_not_started": True,
    }
    acceptance = {
        "phase": "001",
        "status": "INCOMPLETE",
        "criteria": criteria,
        "software_execution_success": all(r["exit_code"] == 0 for r in validation),
        "scientific_data_quality": (
            "Technical consistency supported; material "
            "diversity/geometry/metadata limitations remain"
        ),
        "governance_status": "UNRESOLVED_RELEASE_GATE_INTERNAL_AUDIT_AUTHORIZED",
        "release_gate_open": False,
        "subsequent_experiments_authorized": False,
        "technical_blockers": [],
        "archive": "artifacts/phase_001_review.zip",
        "scope": ("Internal audit only; no training, upload, frozen partition or Phase 002/003"),
    }
    write_json(reports / "ACCEPTANCE.json", acceptance)
    (reports / "REPORT.md").write_text(
        report.replace("FINAL_STATUS", "Statut provisoire : INCOMPLETE."), encoding="utf-8"
    )
    preview = root / ".tools/phase_001_preview.zip"
    write_review_archive(preview, review_payload(root, reports))
    criteria["review_archive_verified"] = True
    acceptance["status"] = "READY_FOR_SCIENTIFIC_REVIEW" if all(criteria.values()) else "INCOMPLETE"
    acceptance["technical_blockers"] = [key for key, value in criteria.items() if not value]
    write_json(reports / "ACCEPTANCE.json", acceptance)
    (reports / "REPORT.md").write_text(
        report.replace("FINAL_STATUS", f"Statut : **{acceptance['status']}**."), encoding="utf-8"
    )
    payload = review_payload(root, reports)
    local_originals = {name: (root / name).read_bytes() for name in payload}
    (reports / "FILE_MANIFEST_SHA256.txt").write_bytes(payload_manifest(local_originals))
    result = write_review_archive(archive, payload)
    write_json(archive.with_suffix(".zip.validation.json"), result)
    print(json.dumps({"status": acceptance["status"], "archive": str(archive), **result}, indent=2))
