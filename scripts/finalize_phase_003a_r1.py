"""Evaluate retained reference callbacks with the documented historical serializer."""
# ruff: noqa: E501 -- report templates preserve prose and table rows.

import csv
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from lidar_debias.decoder_validation.pcd_equivalence import compare_pcd, fingerprints, parse_pcd
from lidar_debias.decoder_validation.review_package import verify_history
from lidar_debias.decoder_validation.scan_alignment import monotone_alignment
from lidar_debias.literature.package import make_manifest, sanitize
from lidar_debias.reproducibility import code_version, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_003a_r1"
REPORT = ROOT / "reports/phase_003a_r1"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    target = ROOT / "artifacts/phase_003a_r1_review.zip"
    if target.exists():
        raise FileExistsError("Preserve final review")
    prior = json.loads((REPORT / "RECONSTRUCTION_RESULTS.json").read_text(encoding="utf-8"))
    write_json(OUT / "pre_serialization_correction_results.json", prior)
    selection = json.loads((OUT / "selected_take_manifest.json").read_text(encoding="utf-8"))
    with (OUT / "reconstructed_scan_inventory.csv").open(encoding="utf-8") as f:
        inventory = list(csv.DictReader(f))
    aggregate = []
    all_results = []
    deltas = []
    zero_count = 0
    begin = time.perf_counter()
    for number, item in enumerate(selection["selected"], 1):
        label = f"R{number:02d}"
        directory = ROOT / "data/raw/WorkLiDAR-201" / item["row"]["take"]
        with (directory / "frames.jsonl").open(encoding="utf-8") as f:
            originals = [json.loads(line) for line in f]
        targets = {}
        original_hashes = []
        for index, original in enumerate(originals):
            points, _ = parse_pcd((directory / original["pcdPath"]).read_bytes())
            digest = fingerprints(points)["multiset"]
            original_hashes.append(digest)
            targets.setdefault(digest, []).append(index)
        scans = [r for r in inventory if r["category"] == label]
        candidates = [[] for _ in originals]
        negative_zeros = 0
        provenance_points = 0
        for scan in scans:
            index = int(scan["index"])
            with np.load(OUT / f"scratch/{label}/scan_{index:05d}.npz") as z:
                points = z["xyzi"].copy()
                provenance_points += len(z["ownership"])
            negative_zeros += int(np.count_nonzero((points == 0) & np.signbit(points)))
            # Exact recorder.js pcdBuffer rule:value||0. No coordinate fitting/tolerance.
            points[points == 0] = 0.0
            for original_index in targets.get(fingerprints(points)["multiset"], []):
                candidates[original_index].append(index)
        aligned = monotone_alignment(candidates)
        results = []
        for index, (original, match) in enumerate(zip(originals, aligned["rows"], strict=True)):
            row = {
                "category": label,
                "original_index": index,
                "status": "UNMATCHED",
                "alignment": match["status"],
                "boundary": "UNKNOWN_NO_COUNTERPART",
                "evaluable": False,
            }
            if match["status"] == "UNIQUE":
                scan = scans[match["reconstructed_index"]]
                with np.load(OUT / f"scratch/{label}/scan_{int(scan['index']):05d}.npz") as z:
                    points = z["xyzi"].copy()
                points[points == 0] = 0.0
                row.update(compare_pcd((directory / original["pcdPath"]).read_bytes(), points))
                delta = original["timestamp"] - float(scan["timestamp"])
                deltas.append(delta)
                row.update(
                    scan_index=match["reconstructed_index"],
                    timestamp_difference_ms=delta,
                    export_policy_selected=scan["sampled"] == "True",
                    boundary=scan["boundary"],
                    evaluable=int(scan["segment"]) > 1,
                    new_point_provenance_traceable=True,
                )
            results.append(row)
        summary = {
            "category": label,
            "activity": item["row"]["activity"],
            "original_frames": len(results),
            "scan_callbacks": len(scans),
            "exact": sum(r.get("ordered_float32_xyzi_equal", False) for r in results),
            "multiset": sum(r["status"] == "MULTISET_EQUIVALENT" for r in results),
            "unmatched": sum(r["status"] == "UNMATCHED" for r in results),
            "evaluable": sum(r["evaluable"] for r in results),
            "exact_timestamp": sum(r.get("timestamp_difference_ms") == 0 for r in results),
            "export_policy_selected": sum(r.get("export_policy_selected", False) for r in results),
            "duplicate_ambiguous_frames": sum(
                r.get("ambiguous_rows_from_geometry", 0) > 0 for r in results
            ),
            "complete_pcd_identical": sum(r.get("complete_pcd_identical", False) for r in results),
            "negative_zero_components_normalized": negative_zeros,
            "traceable_new_points": provenance_points,
        }
        aggregate.append(summary)
        all_results.extend(results)
        zero_count += negative_zeros
    keys = [
        "original_frames",
        "scan_callbacks",
        "exact",
        "multiset",
        "unmatched",
        "evaluable",
        "exact_timestamp",
        "export_policy_selected",
        "duplicate_ambiguous_frames",
        "complete_pcd_identical",
        "traceable_new_points",
    ]
    result = {key: sum(r[key] for r in aggregate) for key in keys}
    result.update(
        selected_takes=len(aggregate),
        scientific_outcome="PARTIAL_PASS" if result["exact"] else "FAIL",
        per_recording=aggregate,
        conditional_interior_rate=1.0 if result["evaluable"] else None,
        unconditional_matching_coverage=(result["exact"] + result["multiset"])
        / result["original_frames"],
        timestamp_difference_ms_min=min(deltas) if deltas else None,
        timestamp_difference_ms_max=max(deltas) if deltas else None,
        replay_resource_measurements=prior,
        serialization_reanalysis_wall_seconds=time.perf_counter() - begin,
        normalization="Exact recorder.js value||0 rule;raw cached callback arrays preserved",
        physical_timing="UNVERIFIED",
        original_row_ownership="AMBIGUOUS_FOR_DUPLICATES",
    )
    write_json(REPORT / "RECONSTRUCTION_RESULTS.json", result)
    write_json(OUT / "final_frame_results.json", all_results)
    fields = sorted({key for r in all_results for key in r})
    for name in [
        "frame_alignment.csv",
        "geometric_equivalence.csv",
        "temporal_equivalence.csv",
        "provenance_validation.csv",
        "boundary_case_analysis.csv",
        "mismatch_inventory.csv",
    ]:
        rows = (
            [r for r in all_results if r["status"] == "UNMATCHED"]
            if name.startswith("mismatch")
            else all_results
        )
        with (OUT / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    baseline = json.loads((REPORT / "PRESERVATION_BASELINE.json").read_text(encoding="utf-8"))
    preservation = verify_history(ROOT, baseline)
    write_json(REPORT / "PRESERVATION_RESULT.json", preservation)
    commands = [
        ["-m", "pytest", "-q"],
        ["-m", "ruff", "check", "src", "scripts", "tests"],
        ["-m", "ruff", "format", "--check", "src", "scripts", "tests"],
    ]
    logs = []
    checks = []
    for command in commands:
        run = subprocess.run(
            [sys.executable, *command],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        checks.append({"command": " ".join(command), "exit_code": run.returncode})
        logs.append(
            "COMMAND: "
            + " ".join(command)
            + "\n"
            + run.stdout
            + run.stderr
            + f"\nEXIT_CODE:{run.returncode}"
        )
    (REPORT / "TEST_RESULTS.txt").write_text(
        "\n\n".join(logs) + "\nInitial Ruff authoring errors were corrected before final checks.\n",
        encoding="utf-8",
    )
    if any(r["exit_code"] for r in checks):
        raise RuntimeError("Required check failed")
    provenance = {
        "code": code_version(ROOT),
        "checks": checks,
        "authorization_provenance": "CONFIRMED_BY_PROJECT_LEADER",
        "reference_code_executed": True,
        "scope": "Synthetic and bounded clean participant replay",
        "reference_source_sha256": sha256_file(
            ROOT / "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js"
        ),
        "bridge_sha256": sha256_file(ROOT / "scripts/reference_decoder_bridge.cjs"),
        "config_sha256": sha256_file(ROOT / "configs/phase_003a_r1.json"),
        "no_external_transmission": True,
        "network_modules_not_loaded": True,
        "OS_firewall_changed": False,
        "no_training": True,
        "no_corruption": True,
        "no_phase_003b": True,
        "software_use_scope": "Internal research permission from project leader;no licence invented",
        "execution_note": "Restricted workspace;VM has no require/process/fetch;reviewed trusted decoder only;not a hostile-code security boundary",
        "serializer_correction": "Raw bridge initially retained negative zero;comparison applies documented recorder value||0. Same cached scans,selection and criteria;no rerun or replacement.",
    }
    write_json(REPORT / "RUN_PROVENANCE.json", provenance)
    write_json(
        REPORT / "PILOT_SELECTION.json",
        {
            "selected_count": len(aggregate),
            "selection_rule": selection["config_sha256"],
            "categories": [
                {"category": r["category"], "activity": r["activity"]} for r in aggregate
            ],
            "private_manifest": "outputs/phase_003a_r1/selected_take_manifest.json",
            "replacement": False,
        },
    )
    resources = json.loads(
        (OUT / "computational_resource_summary.json").read_text(encoding="utf-8")
    )
    write_json(REPORT / "RESOURCE_USAGE.json", resources)
    report = f"""# Phase 003A-R1 — résultats du pilote contrôlé

Décision scientifique unique : **{result["scientific_outcome"]}**.
Autorisation : **CONFIRMED_BY_PROJECT_LEADER**. Le responsable confirme aussi le
consentement applicable au décodage interne et l'absence de condition institutionnelle
supplémentaire en attente pour ce pilote. Aucun certificat éthique ou licence n'est inventé.

{len(aggregate)} prises sélectionnées selon la règle approuvée,sans remplacement.
{result["original_frames"]} PCD originaux comparés à {result["scan_callbacks"]} callbacks.
{result["exact"]} égalités XYZI ordonnées exactes,{result["multiset"]} égalités par multiensemble,
{result["unmatched"]} trames sans contrepartie géométrique identifiée.
{result["evaluable"]} contreparties intérieures identifiées ; taux conditionnel
{result["conditional_interior_rate"]},couverture inconditionnelle {result["unconditional_matching_coverage"]:.6f}.
Les trames sans correspondance restent dans le dénominateur global ; leur caractère
intérieur n'est pas établi par une égalité géométrique et aucune exclusion favorable n'est faite.

{result["complete_pcd_identical"]} PCD complets identiques. Les écarts XYZ/intensité des
paires exactes sont nuls ; aucune distance n'est calculée par ajustement pour les trames
non appariées. {result["exact_timestamp"]} horodatages exactement égaux ; écarts observés
entre {result["timestamp_difference_ms_min"]} et {result["timestamp_difference_ms_max"]} ms.
{result["export_policy_selected"]} paires correspondent également à la sélection de la
politique d'export du refactor. Aucune tolérance d'alignement ni décalage ajusté n'est ajouté.

{result["traceable_new_points"]} points reconstruits portent une provenance locale
paquet/bloc/slot/laser/retour/segment/révision. {result["duplicate_ambiguous_frames"]} trames
appariées contiennent des doublons empêchant une attribution unique des lignes originales
à partir de la géométrie seule. Le laser slot%16 est une interprétation logicielle ;
sa justesse physique et la temporisation physique restent non vérifiées.

La première frontière manque de pré-roll et reste inconnue. La queue finale est conservée
dans la comptabilité comme incomplète,non callback. Les frontières sont déterminées avant
comparaison géométrique. Une frontière intérieure observée ne prouve pas l'absence de
pertes à l'acquisition. Les trames non appariées demandent une investigation temporelle
et de frontière ; leur cause n'est pas démontrée par ce pilote.

Le pont initial préservait le zéro négatif. Le sérialiseur des auteurs applique `value||0`.
L'application exacte de cette règle documentée aux mêmes scans en cache normalise
{zero_count} composantes. Les résultats initiaux et tableaux bruts sont conservés localement.
Ce correctif de sérialisation ne modifie ni coordonnées non nulles,ni sélection,ni seuils.
Le code original JS,son instrumentation de provenance et le port Python passent les
tests synthétiques numériques simple/double retour,avec distances et intensités variées.

Temps de replay,écriture et vérification : {resources["wall_seconds"]:.3f} s ; CPU du parent
Python {resources["parent_cpu_seconds"]:.3f} s. CPU Node et pic mémoire non instrumentés.
Scratch local : {resources["scratch_bytes"]} octets. Ces mesures incluent la compression
des scans et la conservation de provenance ; elles ne sont pas un benchmark capteur pur.
Les sources et résultats détaillés restent locaux ; l'archive contient les seuls agrégats.

Les contrôles complets pytest et Ruff sont dans TEST_RESULTS.txt. Les empreintes des
entrées sélectionnées sont vérifiées avant/après chaque prise ; {preservation["historical_files_verified"]}
fichiers historiques sont inchangés. Aucun entraînement,corruption,partition figée ou
Phase003B n'est exécuté. Toute expansion nécessite une nouvelle autorisation scientifique.
"""
    (REPORT / "REPORT.md").write_text(report, encoding="utf-8")
    docs = {
        "SCIENTIFIC_DECISION.md": f"# Decision\n\n{result['scientific_outcome']}. Exact geometric correspondence is supported for the reported subset;temporal/export correspondence,unmatched boundaries and original-row ownership remain limitations. No expansion authorized.\n",
        "DECODER_PROVENANCE.md": "# Reference provenance\n\nCommit4a098f4474320f103f14cdc08a13ac69ea20862f,release1.0.0. Exact decoder SHA is in RUN_PROVENANCE.json;historical uncommitted acquisition source identity remains unverified. No npm packages installed. Reviewed decoder uses Buffer only;network/acquisition/tracker/identity modules never loaded. First-party instrumentation inserts ownership immediately before each point append,without changing numerical expressions. The original and instrumented code agree on synthetic float32 outputs. Recorder serialization normalizes signed zero. Node runtime recorded in test environment;physical timing discrepancy3.15 versus1.73 microseconds remains unresolved.\n",
        "GEOMETRIC_EQUIVALENCE.md": "# Geometry\n\nSee RECONSTRUCTION_RESULTS.json for exact counts. Full XYZI bytes,point count,intensity,duplicates and complete PCD identity are compared;no ICP,point deletion,coordinate fitting or tolerance. Unmatched frames remain explicit. Raw cached JS arrays and historically serialized representations differ only in documented signed-zero normalization.\n",
        "TEMPORAL_EQUIVALENCE.md": "# Time\n\nGeometry-derived unique monotone candidates use all callbacks,not only replay exports. Timestamp differences and the independently fixed5ms export sampling rule are reported separately. Identical geometry does not prove exact export-policy identity. No clock offsets are fitted. Host clock semantics are source documented;physical hardware point time remains unverified.\n",
        "PACKET_PROVENANCE_VALIDATION.md": "# Provenance\n\nAll callback points retain packet ordinal,block,slot,native slot%16,software return group,segment and calibration revision. Packet timestamps remain in local packet inventory. Newly decoded ownership is traceable;duplicate original XYZI rows do not identify unique original ownership. Physical channel accuracy is not independently validated. A reconstructed equivalent baseline is plausible for a future study,which is not authorized here.\n",
        "BOUNDARY_CASE_ANALYSIS.md": "# Boundaries\n\nInitial segment unknown for missing pre-roll;subsequent observed wrap-to-wrap callbacks interior-supported,not proof of no captured loss. EOF buffered tail incomplete and not callback. All callbacks precede export sampling;unmatched original frames remain unknown without a proven counterpart. Tail counts are in per-recording replay measurements. No boundary discarded based on mismatch.\n",
        "MISMATCH_ANALYSIS.md": "# Mismatches\n\nUnmatched originals remain in overall coverage and local mismatch inventory. No arbitrary nearest scan,point deletion or replacement is applied. Missing pre-roll,export clock and sampling state are hypotheses,not established causes. Signed-zero serialization error was demonstrated and corrected using the already inspected recorder rule;raw attempts are retained.\n",
        "LIMITATIONS.md": "# Limits\n\nSmall deterministic pilot,single dataset;no generalization or novelty claim. Historical full acquisition identity,physical timing/channel accuracy,unmatched scan ownership and exact historical export state remain unresolved. VM isolation restricts available APIs but is not a hostile-code sandbox. No host firewall or unrelated user services changed;reviewed execution path contains no network modules. CPU child and peak memory not measured;parent CPU and full wall time are reported. Detailed scratch is private,not a permanent training dataset.\n",
        "HANDOFF.md": "# Handoff\n\nReview REPORT.md,RECONSTRUCTION_RESULTS.json,governance and execution provenance. Preserve all revisions. No Phase003B,packet removal,training or expansion authorized. Detailed scans and provenance remain under outputs/phase_003a_r1/scratch. Current source correction and initial attempt evidence are explicit.\n",
        "EXECUTIVE_SUMMARY.md": report,
    }
    for name, text in docs.items():
        (REPORT / name).write_text(text, encoding="utf-8")
    write_json(
        REPORT / "ACCEPTANCE.json",
        {
            "scientific_outcome": result["scientific_outcome"],
            "software_execution_status": "COMPLETED",
            "historical_correspondence_full_pass": False,
            "author_provenance": "CONFIRMED_BY_PROJECT_LEADER",
            "counts": {k: result[k] for k in keys},
            "next_phase_authorized": False,
            "checks": checks,
        },
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = REPORT / "figures"
    folder.mkdir(exist_ok=True)
    plots = {
        "frame_counts": ("Frames per category", ["original_frames", "scan_callbacks"]),
        "matching_outcomes": ("Matching outcomes", ["exact", "multiset", "unmatched"]),
        "temporal_outcomes": (
            "Temporal/export outcomes",
            ["exact_timestamp", "export_policy_selected"],
        ),
        "provenance_coverage": (
            "New reconstructed points with ownership",
            ["traceable_new_points"],
        ),
    }
    for name, (title, metrics) in plots.items():
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for i, key in enumerate(metrics):
            ax.bar(
                np.arange(len(aggregate)) + i * 0.23,
                [r[key] for r in aggregate],
                width=0.23,
                label=key,
            )
        ax.set_xticks(np.arange(len(aggregate)), [r["category"] for r in aggregate])
        ax.legend()
        ax.set_title(title)
        fig.savefig(folder / (name + ".png"), dpi=140)
        plt.close(fig)
    for name, title, labels, values in [
        (
            "coordinate_discrepancies",
            "Exact matched XYZ residuals only;unmatched excluded",
            ["zero residual pairs"],
            [result["exact"]],
        ),
        (
            "boundary_accounting",
            "Boundary accounting",
            ["initial unknown segments", "incomplete tails", "unmatched originals"],
            [len(aggregate), len(aggregate), result["unmatched"]],
        ),
        (
            "resources",
            "Observed runtime;CPU excludes Node",
            ["replay wall s", "parent CPU s"],
            [resources["wall_seconds"], resources["parent_cpu_seconds"]],
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ax.bar(labels, values)
        ax.set_title(title)
        fig.savefig(folder / (name + ".png"), dpi=140)
        plt.close(fig)
    names = [
        "AGENTS.md",
        "pyproject.toml",
        "uv.lock",
        "configs/phase_003a_r1.json",
        "docs/decisions/PHASE_003A_R1_AUTHORIZATION.md",
        "scripts/reference_decoder_bridge.cjs",
    ]
    for directory in ["src", "scripts", "tests"]:
        names += [
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / directory).rglob("*.py")
            if "__pycache__" not in p.parts
        ]
    names += [
        p.relative_to(ROOT).as_posix()
        for p in REPORT.rglob("*")
        if p.is_file() and p.name != "FILE_MANIFEST_SHA256.txt"
    ]
    payload = {name: (ROOT / name).read_bytes() for name in sorted(set(names))}
    manifest = "reports/phase_003a_r1/FILE_MANIFEST_SHA256.txt"
    (ROOT / manifest).write_bytes(make_manifest(payload))
    payload = {
        name: content if name.endswith(".png") else sanitize(content)
        for name, content in payload.items()
    }
    payload[manifest] = make_manifest(payload)
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, content in sorted(payload.items()):
            z.writestr(name, content)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and z.read(manifest) == make_manifest(
            {n: z.read(n) for n in z.namelist() if n != manifest}
        )
        assert not any(
            n.startswith(("outputs/", "data/")) or n.endswith((".pcd", ".pcap", ".npz", ".js"))
            for n in z.namelist()
        )
    digest = sha256_file(target)
    target.with_suffix(".zip.sha256").write_text(
        digest + "  " + target.name + "\n", encoding="utf-8"
    )
    write_json(
        target.with_suffix(".zip.validation.json"),
        {
            "files": len(payload),
            "manifest_entries": len(payload) - 1,
            "crc_ok": True,
            "manifest_ok": True,
            "sha256": digest,
            "detached_sha256_ok": sha256_file(target) == digest,
            **verify_history(ROOT, baseline),
        },
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
