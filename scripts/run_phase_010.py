# ruff: noqa: E501 -- scientific prose, exact selectors and figure labels.
"""Consolidate immutable Phase009 evidence; never decode, infer, fit or select models."""

import argparse
import hashlib
import importlib.metadata
import io
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase_010"
OUT = ROOT / "outputs/phase_010"
PREV = ROOT / "reports/phase_009"
R1 = ROOT / "outputs/phase_009/revision_001"
EXPECTED = "c8f13b0bd848db7e9b0d97c0cb74c7684abf384872c4d83da71311cfa264cd21"
COLORS = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
REQUIRED = (
    "REPORT.md ACCEPTANCE.json EXECUTIVE_SUMMARY.md FINAL_SCIENTIFIC_CONTRIBUTIONS.md "
    "PRIMARY_ENDPOINT_VERIFICATION.md CONSOLIDATED_RESULTS.csv CLAIM_EVIDENCE_MATRIX.csv "
    "MANUSCRIPT_NUMERICAL_FACTS.json MECHANISTIC_SYNTHESIS.md CALIBRATION_SYNTHESIS.md "
    "NEGATIVE_RESULTS.md NOVELTY_MATRIX.csv VERIFIED_REFERENCES.bib THREATS_TO_VALIDITY.md "
    "REVIEWER_OBJECTIONS.md NUMERICAL_CORRECTION_AUDIT.md MANUSCRIPT_OUTLINE.md "
    "FIGURE_INVENTORY.md TABLE_INVENTORY.md REPRODUCIBILITY_GUIDE.md RELEASE_READINESS.md "
    "LIMITATIONS.md SCIENTIFIC_DECISION.md TEST_RESULTS.txt RUN_PROVENANCE.json "
    "FILE_MANIFEST_SHA256.txt HANDOFF.md"
).split()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def doc(name, value):
    (REPORT / name).write_text(value.strip() + "\n", encoding="utf-8")


def macro_f1(matrix):
    """Four fixed classes; undefined class F1 is zero, as in the frozen estimand."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (4, 4) or not np.isfinite(m).all() or (m < 0).any():
        raise ValueError("A finite nonnegative four-class confusion matrix is required")
    denom = m.sum(axis=0) + m.sum(axis=1)
    return float(np.divide(2 * m.diagonal(), denom, out=np.zeros(4), where=denom > 0).mean())


def verify_previous_archive():
    path = ROOT / "artifacts/phase_009_review.zip"
    assert sha(path) == EXPECTED
    assert path.with_suffix(".zip.sha256").read_text().split()[0] == EXPECTED
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == 103 and z.testzip() is None
        manifest_name = next(n for n in z.namelist() if n.endswith("FILE_MANIFEST_SHA256.txt"))
        count = 0
        for line in z.read(manifest_name).decode().splitlines():
            expected, name = line.split("  ", 1)
            assert hashlib.sha256(z.read(name)).hexdigest() == expected, name
            count += 1
        assert count == 102
        report_name = next(n for n in z.namelist() if n.endswith("/REPORT.md"))
        assert z.read(report_name) == (PREV / "REPORT.md").read_bytes()
        # All imported aggregates must be the accepted archived bytes, not loose replacements.
        for name in z.namelist():
            target = ROOT / name
            if target.is_file():
                assert target.read_bytes() == z.read(name), name
        return {"entries": 103, "verified_internal_hashes": count, "crc_errors": 0}


def archive_csv(name):
    with zipfile.ZipFile(ROOT / "artifacts/phase_009_review.zip") as z:
        path = next(n for n in z.namelist() if n.endswith("/" + name))
        return pd.read_csv(io.BytesIO(z.read(path)), dtype={"model_seed": str})


def endpoint_from_archive():
    """Independent closed-form recomputation; does not import Phase009 metric code."""
    cm = archive_csv("CONFUSION_MATRICES.csv")
    rows = cm[(cm.model == "P1") & (cm.mechanism == "burst") & (cm.rate == 0.5)]
    scores = []
    for (ms, cs, arm), part in rows.groupby(["model_seed", "corruption_seed", "arm"]):
        m = np.zeros((4, 4))
        assert len(part) == 16
        for row in part.itertuples():
            m[row.true_class, row.predicted_class] = row.take_equal_count
        np.testing.assert_allclose(m.sum(), 32, atol=1e-11, rtol=0)
        scores.append(
            {"model_seed": ms, "corruption_seed": cs, "arm": arm, "macro_f1": macro_f1(m)}
        )
    s = pd.DataFrame(scores)
    pairs = s.pivot(index=["model_seed", "corruption_seed"], columns="arm", values="macro_f1")
    assert pairs.shape == (15, 3)
    for first, second in [("A", "C"), ("A", "B"), ("C", "B")]:
        pairs[first + "_minus_" + second] = pairs[first] - pairs[second]
    old = (
        archive_csv("PRIMARY_PAIRED_SEED_EFFECTS.csv")
        .set_index(["model_seed", "corruption_seed"])
        .sort_index()
    )
    pairs = pairs.sort_index()
    np.testing.assert_allclose(pairs.A_minus_C, old.A_minus_C, atol=2e-15, rtol=0)
    for arm in "ABC":
        np.testing.assert_allclose(pairs[arm], old["macro_f1_" + arm], atol=2e-15, rtol=0)
    return pairs.reset_index(), {
        "A": float(pairs.A.mean()),
        "B": float(pairs.B.mean()),
        "C": float(pairs.C.mean()),
        "A_minus_C": float(pairs.A_minus_C.mean()),
        "minimum": float(pairs.A_minus_C.min()),
        "maximum": float(pairs.A_minus_C.max()),
        "positive_pairs": int((pairs.A_minus_C > 0).sum()),
        "pairs": len(pairs),
        "C_minus_B": float(pairs.C_minus_B.mean()),
        "estimand": "mean15 [F1(sum32 take-normalized confusion A) - F1(same C)]",
        "not": "mean per-take F1, pooled seeds F1, independent participants or confidence interval",
        "source": "accepted Phase009 ZIP: reports/phase_009/CONFUSION_MATRICES.csv",
    }


def preserve_history():
    baseline_path = OUT / "historical_integrity.local.json"
    if baseline_path.exists():
        baseline = read(baseline_path)
    else:
        files = set()
        for folder in [
            "reports",
            "artifacts",
            "configs",
            "docs",
            "scripts",
            "src",
            "tests",
            "references",
            "paper",
            "experiments",
        ]:
            for p in (ROOT / folder).rglob("*"):
                rel = p.relative_to(ROOT).as_posix()
                if p.is_file() and "phase_010" not in rel and "__pycache__" not in rel:
                    files.add(p)
        files.update(p for p in (ROOT / "outputs/phase_009").rglob("*") if p.is_file())
        for model in read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")["models"]:
            files.update(ROOT / p for p in model["paths"])
        files.update(ROOT / p for p in ["AGENTS.md", "pyproject.toml", "uv.lock"])
        baseline = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}
        dump(baseline_path, baseline)
    for path, expected in baseline.items():
        assert sha(ROOT / path) == expected, "Historical mutation: " + path
    return baseline


def prediction_integrity():
    """Hash existing output files only; never open participant captures or run inference."""
    final = sorted((R1 / "predictions").glob("*/*.npz"))
    original = sorted((ROOT / "outputs/phase_009/predictions").glob("*/*.npz"))
    completed = sorted((R1 / "predictions").glob("*/complete.json"))
    assert len(final) == 2912 and len(completed) == 32 and len(original) == 456
    assert all(read(p)["raw_unchanged"] and read(p)["cases"] == 91 for p in completed)
    assert len(list((ROOT / "outputs/phase_009/predictions").glob("*/complete.json"))) == 5
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in final + original}
    dump(OUT / "prediction_hashes.local.json", manifest)
    # Sanitized positional keys are for integrity, not model inputs or independent subjects.
    dump(
        REPORT / "PREDICTION_HASHES.json",
        {
            "R1_accepted": {f"file_{i:04d}": sha(p) for i, p in enumerate(final)},
            "R0_excluded": {f"file_{i:04d}": sha(p) for i, p in enumerate(original)},
            "path_mapping": "Private outputs/phase_010/prediction_hashes.local.json; no identities released",
        },
    )
    frozen = read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")
    for model in frozen["models"]:
        assert all(sha(ROOT / p) == h for p, h in model["paths"].items())
    dump(
        REPORT / "MODEL_HASHES.json",
        [{"model": m["model"], "seed": m["seed"], "files": m["paths"]} for m in frozen["models"]],
    )
    return {
        "accepted_prediction_files": len(final),
        "excluded_prediction_files": len(original),
        "accepted_complete_takes": 32,
        "excluded_complete_takes": 5,
        "excluded_partial_takes": 1,
        "models_verified": len(frozen["models"]),
    }


def novelty():
    catalogue = pd.read_csv(ROOT / "reports/phase_004/CATALOGUE_REUSE.csv")
    assert len(catalogue) == 81 and catalogue.id.nunique() == 81
    catalogue.to_csv(REPORT / "supplement/CATALOGUE_REUSE.csv", index=False)
    checked = read(ROOT / "scripts/phase_010_novelty.json")
    matrix = pd.DataFrame(checked["works"])
    matrix["claim_strength"] = "SCOPED_EMPIRICAL_CONTRIBUTION; PRIORITY_UNPROVEN"
    matrix["verified_date"] = checked["verification_date"]
    matrix.to_csv(REPORT / "NOVELTY_MATRIX.csv", index=False)
    base = pd.read_csv(ROOT / "reports/phase_002/VERIFIED_REFERENCES.csv").fillna("")
    extra = pd.read_csv(ROOT / "reports/phase_002b/ADDITIONAL_VERIFIED_REFERENCES.csv").fillna("")
    metadata = pd.concat([base, extra]).set_index("id")
    bib = []
    for work in checked["works"]:
        row = metadata.loc[work["id"]]
        year, venue = int(row.year), row.venue
        if "arxiv.org/abs/" in work["url"]:
            year = 2000 + int(work["url"].rsplit("/", 1)[-1][:2])
            venue = "arXiv author preprint (edition specified in note)"
        fields = {
            "title": row.title,
            "author": row.authors.replace(";", " and "),
            "year": str(year),
            "howpublished": venue,
            "url": work["url"],
            "note": work["identifier"] + "; " + work["uncertainty"],
        }
        bib.append(
            "@misc{"
            + work["id"]
            + ",\n"
            + ",\n".join(
                "  " + k + " = {" + str(v).replace("&", r"\&") + "}" for k, v in fields.items()
            )
            + "\n}"
        )
    doc("VERIFIED_REFERENCES.bib", "\n\n".join(bib))
    doc(
        "NOVELTY_CHECKPOINT.md",
        """# Targeted novelty checkpoint

Reused all 81 eligible catalogue entries; rechecked 11 closest primary records/abstracts
or targeted primary passages on 2026-12-03. Reading depth and edition differences remain
explicit in NOVELTY_MATRIX.csv. No full systematic update or exhaustive priority search.
The contribution is controlled paired measurement on this dataset, not invention of
point corruptions, packet streaming, missingness-aware recurrence, confidence rejection,
temperature scaling or sensor-aware simulation. No 'first benchmark' statement is justified.

The StrObe PMLR HTML lists five authors including Shun Da Suo; the prior reviewed
proceedings PDF lists six including Simon Suo and Rui Hu. BibTeX retains that prior
PDF citation rather than silently changing the historical record. B002 journal issue
year and preprint year differ; BibTeX cites the reviewed preprint edition. GRU-D's
2016 preprint is distinct from its 2018 journal edition. B009 direct HTML/PDF opening
failed; indexed primary CVF PDF passages were accessible through targeted search.
These are bibliographic issues, not replications.

Primary links, identifiers, overlap, scoped distinctions and unresolved questions are
recorded per row. General claims are already established by R026/R032/B002/B003;
packet streaming by B001; sensor-aware simulation by B010; temporal missingness by
R033; geometric HAR by R015; selective shift by B004/R044; 3D calibration by B009.
Our incremental evidence is the actual packet/control/decoder/export comparison plus
frozen calibration transfer in the approved HAR setting. General novelty remains uncertain.
""",
    )


def tables():
    names = [
        "CONDITION_COMPARISON.csv",
        "FINAL_RECOGNITION_RESULTS.csv",
        "SECONDARY_PAIRED_CONTRASTS.csv",
        "PER_CLASS_RESULTS.csv",
        "PER_CLASS_DEGRADATION.csv",
        "RECORDING_VARIATION.csv",
        "PAIRED_RECORDING_VARIATION.csv",
        "NOMINAL_BLOCK_RESULTS.csv",
        "MODEL_SEED_SENSITIVITY.csv",
        "CORRUPTION_SEED_SENSITIVITY.csv",
        "MODEL_RANKINGS.csv",
        "MODEL_PAIRED_CONTRASTS.csv",
        "AURC_RESULTS.csv",
        "PER_CLASS_COVERAGE.csv",
        "REALIZED_LOSS_BUDGETS.csv",
        "REALIZED_PACKET_RUNS.csv",
        "TEMPORAL_AVAILABILITY.csv",
        "SELECTIVE_AGGREGATES.csv",
        "SELECTIVE_RESULTS.csv",
        "CALIBRATION_TRANSFER_AGGREGATES.csv",
        "CALIBRATION_TRANSFER_RESULTS.csv",
    ]
    for name in names:
        shutil.copyfile(PREV / name, REPORT / "supplement" / name)
    for phase, names in [
        ("006", ["DEVELOPMENT_COMPARISON.md", "MODEL_COMPLEXITY.csv"]),
        ("007", ["MODEL_SELECTION.md", "MODEL_COMPARISON.csv", "SHORTCUT_DIAGNOSTICS.md"]),
        (
            "008",
            ["CALIBRATION_AGGREGATES.csv", "SELECTIVE_AGGREGATES.csv", "CALIBRATION_PROTOCOL.md"],
        ),
    ]:
        for name in names:
            shutil.copyfile(
                ROOT / "reports" / ("phase_" + phase) / name,
                REPORT / "supplement" / ("phase" + phase + "_" + name),
            )
    comparison = archive_csv("CONDITION_COMPARISON.csv")
    comparison["source_artifact"] = "reports/phase_009/CONDITION_COMPARISON.csv"
    comparison.to_csv(REPORT / "CONSOLIDATED_RESULTS.csv", index=False)
    comparison.to_csv(REPORT / "tables/T4_primary_secondary.csv", index=False)
    partition = pd.DataFrame(read(ROOT / "outputs/phase_005/partition.local.json"))
    roles = ["train", "validation", "calibration", "test", "purged"]
    partition_rows = []
    for role in roles:
        group = partition[partition.role == role]
        partition_rows.append(
            {
                "role": role,
                "takes": len(group),
                **{
                    activity: int((group.activity == activity).sum())
                    for activity in ["standing", "walking", "sitting", "lying"]
                },
                "nominal_blocks": group.block.nunique(),
            }
        )
    partitions = pd.DataFrame(partition_rows)
    assert partitions.takes.tolist() == [72, 31, 33, 32, 33]
    partitions["source"] = "reports/phase_004/PARTITION_FEASIBILITY.md; frozen partition hash"
    partitions["independence"] = "Nominal blocks not independently verified sessions"
    partitions.to_csv(REPORT / "tables/T1_dataset_partition.csv", index=False)
    cfg = yaml.safe_load((ROOT / "configs/phase_009.yaml").read_text())
    protocol = [
        {"item": k, "value": json.dumps(v), "source": "configs/phase_009.yaml"}
        for k, v in cfg.items()
    ]
    pd.DataFrame(protocol).to_csv(REPORT / "tables/T2_protocol.csv", index=False)
    descriptions = {
        "P0": "Frozen inherited PointNet 1024D embeddings; masked mean; common 512/256/4 head",
        "P1": "Same frozen backbone; 64-unit tanh feature attention; common head; primary model",
        "P5": "Same frozen backbone; 8 spatial+6 temporal descriptors; residual gate/time/age terms",
        "strong_GRUD": "Same frozen backbone; 1024D input decay; 128D recurrent state; common head",
        "pointnet": "Original adapted XYZI PointNet, masked temporal mean, trained from scratch",
        "trust": "V1 compact encoder/GRU, 14 quality descriptors, time embedding, decay and age",
        "grud": "Compact GRU-D adaptation, whole-observation masks and receipt intervals",
        "random_forest": "59 geometry/temporal statistics; 200 trees; training-selected leaf size",
        "prior": "Frozen training prior; deterministic argmax tie; no learned recognition geometry",
    }
    models = read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")["models"]
    specs = []
    complexity = pd.read_csv(ROOT / "reports/phase_007/MODEL_COMPLEXITY.csv")
    original_complexity = pd.read_csv(ROOT / "reports/phase_006/MODEL_COMPLEXITY.csv")
    for model, desc in descriptions.items():
        group = [m for m in models if m["model"] == model]
        source = complexity[complexity.model == ("GRUD" if model == "strong_GRUD" else model)]
        specs.append(
            {
                "model": model,
                "description": desc,
                "instances": len(group),
                "seeds": json.dumps([m["seed"] for m in group]),
                "trainable_parameters_phase007": source.trainable_parameters.iloc[0]
                if len(source)
                else None,
                "frozen_backbone_parameters_phase007": source.frozen_backbone_parameters.iloc[0]
                if len(source)
                else None,
                "parameters_phase006": original_complexity[
                    original_complexity.model == model
                ].parameters.iloc[0]
                if model in original_complexity.model.values
                else None,
                "source": "phase008 FROZEN_MODEL_MANIFEST; phase007 REVISED_ARCHITECTURE; "
                "phase006 BASELINE_IMPLEMENTATION; parameter count absent if not comparable",
            }
        )
    pd.DataFrame(specs).to_csv(REPORT / "tables/T3_model_specifications.csv", index=False)
    selective = archive_csv("SELECTIVE_AGGREGATES.csv")
    calibration = archive_csv("CALIBRATION_TRANSFER_AGGREGATES.csv")
    for data, name in [
        (selective, "T5_frozen_thresholds"),
        (calibration, "T5_calibration_transfer"),
    ]:
        data[
            (data.model == "P1")
            & (data.mechanism == "burst")
            & (data.rate == 0.5)
            & (data.arm == "C")
        ].to_csv(REPORT / "tables" / (name + ".csv"), index=False)
    dev = pd.read_csv(ROOT / "reports/phase_007/CONDITION_COMPARISON.csv")
    dev = dev[(dev.model == "P1") & (dev.condition == "clean")]
    test = comparison[(comparison.model == "P1") & (comparison.mechanism == "clean")]
    pd.DataFrame(
        [
            {
                "role": "validation",
                "model": "P1",
                "condition": "clean",
                "takes": 31,
                "macro_f1": dev.macro_f1.mean(),
                "source": "phase007/CONDITION_COMPARISON.csv",
            },
            {
                "role": "test",
                "model": "P1",
                "condition": "clean",
                "takes": 32,
                "macro_f1": test.macro_f1.iloc[0],
                "source": "phase009/CONDITION_COMPARISON.csv",
            },
        ]
    ).to_csv(REPORT / "supplement/DEVELOPMENT_TEST_CONTEXT.csv", index=False)
    return comparison


def figures(comparison, pairs):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )
    inventory = []

    def save(fig, name, caption, source):
        fig.savefig(REPORT / "figures" / (name + ".pdf"), bbox_inches="tight")
        fig.savefig(REPORT / "figures" / (name + ".png"), dpi=350, bbox_inches="tight")
        plt.close(fig)
        inventory.append({"figure": name, "caption": caption, "source": source})

    def box(ax, x, y, width, height, text, color="#EAF1F5"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=.012",
                facecolor=color,
                edgecolor="#334155",
                linewidth=0.8,
            )
        )
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9)

    def arrow(ax, start, end):
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=11, color="#475569", linewidth=1
            )
        )

    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    box(
        ax, 0.02, 0.63, 0.19, 0.25, "WorkLiDAR-201\n201 takes; one person/room\nRaw files immutable"
    )
    box(
        ax,
        0.29,
        0.63,
        0.24,
        0.25,
        "Partition and model lock\n72 train / 31 validation\n33 calibration / 32 test\n33 purged: never opened",
    )
    box(
        ax,
        0.62,
        0.63,
        0.33,
        0.25,
        "Locked test matrix\nA/B/C × 2 loss patterns × 3 rates\n× 5 corruption seeds; clean once\n25 model instances, no refitting",
    )
    arrow(ax, (0.22, 0.755), (0.28, 0.755))
    arrow(ax, (0.54, 0.755), (0.61, 0.755))
    box(
        ax,
        0.04,
        0.12,
        0.25,
        0.28,
        "Pinned decoder + export policy\nPacket/block provenance\nExact retained XYZI\nReceipt times: timing proxies",
    )
    box(
        ax,
        0.38,
        0.12,
        0.25,
        0.28,
        "Causal inference contract\n2 s horizon / 1 s stride\n3 s prefix / 1,024 points\nTraining-only normalization",
    )
    box(
        ax,
        0.72,
        0.12,
        0.25,
        0.28,
        "Take-equal assessment\nPrimary A−C, 15 seed pairs\nRecognition + coverage/risk\nDescriptive scope only",
    )
    arrow(ax, (0.78, 0.62), (0.78, 0.48))
    arrow(ax, (0.78, 0.48), (0.165, 0.48))
    arrow(ax, (0.165, 0.48), (0.165, 0.41))
    arrow(ax, (0.30, 0.26), (0.37, 0.26))
    arrow(ax, (0.64, 0.26), (0.71, 0.26))
    ax.set_title("Packet-aware HAR benchmark: frozen evidence flow", pad=12)
    save(
        fig,
        "F1_pipeline",
        "Protocol schematic, not additional experimental data. "
        "Purged take count comes only from the frozen manifest.",
        "configs/phase_009.yaml; T1/T2",
    )

    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    entries = [
        (
            0.04,
            "A: random point deletion",
            "Clean scan membership\nRandom points removed\nCount matched to B\nClean export schedule",
        ),
        (
            0.37,
            "B: packet ownership deletion",
            "Delete packet-owned points\nClean scan membership retained\nSame packet mask as C\nClean export schedule",
        ),
        (
            0.70,
            "C: native packet replay",
            "Remove selected MSOP packets\nDIFOP retained; replay decoder\nRecompute scans and exports\nApply causal clipping",
        ),
    ]
    for x, title, text in entries:
        arm = title[0]
        box(
            ax,
            x,
            0.28,
            0.26,
            0.58,
            title + "\n\n" + text,
            {"A": "#DBEEF8", "B": "#FBE6DA", "C": "#DCF3EA"}[arm],
        )
        # Abstract colored units depict control structure, not measured sensor geometry.
        for j in range(8):
            keep = j not in ({1, 3, 5, 7} if arm == "A" else {2, 3, 4, 5})
            ax.add_patch(
                plt.Rectangle(
                    (x + 0.012 + j * 0.029, 0.13),
                    0.023,
                    0.06,
                    facecolor=COLORS[arm] if keep else "#ECECEC",
                )
            )
    ax.text(
        0.5,
        0.02,
        "Schematic units only. A/B match point budgets; B/C share packet masks.\n"
        "A/C downstream window budgets differ; B/C is not an isolated temporal intervention.",
        ha="center",
        va="bottom",
    )
    ax.set_title("Three controlled corruption arms", pad=12)
    save(
        fig,
        "F2_abc_mechanisms",
        "Illustrative control structure; gray units denote deletion. "
        "Units are not channel identities or measured geometry.",
        "phase009/PIPELINE_VALIDATION.md",
    )

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for arm in "ABC":
        axes[0].scatter(
            np.full(len(pairs), "ABC".index(arm)), pairs[arm], color=COLORS[arm], alpha=0.65, s=18
        )
        axes[0].plot(
            ["ABC".index(arm) - 0.18, "ABC".index(arm) + 0.18],
            [pairs[arm].mean()] * 2,
            color="black",
            linewidth=2,
        )
    axes[0].set(
        xticks=range(3),
        xticklabels=list("ABC"),
        ylim=(0, 1.02),
        ylabel="Take-equal pooled Macro-F1",
        title="P1: 50% burst32, 2 s windows",
    )
    axes[1].scatter(range(1, 16), pairs.A_minus_C, color=COLORS["A"], s=24)
    axes[1].axhline(pairs.A_minus_C.mean(), color="#CC79A7", label="Equal seed mean")
    axes[1].set(
        ylim=(0, 0.5),
        xlabel="Paired model/corruption seed index",
        ylabel="Macro-F1(A) − Macro-F1(C)",
        title="15 paired contrasts; not independent people",
    )
    axes[1].legend(frameon=False, fontsize=8)
    save(
        fig,
        "F3_primary_endpoint",
        "Points are three model by five corruption seed results; "
        "horizontal marks are means, not confidence intervals.",
        "PRIMARY_RECOMPUTED_PAIRS.csv",
    )

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    p1 = comparison[comparison.model == "P1"]
    clean = p1[p1.mechanism == "clean"].macro_f1.iloc[0]
    for ax, arm in zip(axes, "ABC", strict=True):
        for mechanism, marker, color in [
            ("independent", "o", "#0072B2"),
            ("burst", "s", "#D55E00"),
        ]:
            data = p1[(p1.arm == arm) & (p1.mechanism == mechanism)].sort_values("rate")
            ax.plot(
                [0] + (data.rate * 100).tolist(),
                [clean] + data.macro_f1.tolist(),
                marker=marker,
                color=color,
                label=mechanism,
            )
        ax.set(ylim=(0, 1.02), xlim=(0, 51), xlabel="Target loss (%)", title="Arm " + arm)
    axes[0].set_ylabel("Take-equal pooled Macro-F1")
    axes[0].legend(frameon=False)
    save(
        fig,
        "F4_loss_patterns",
        "Equal seed means; clean reference reused for plotting. "
        "Target loss is distinct from realized integer packet budgets.",
        "CONSOLIDATED_RESULTS.csv; model=P1",
    )

    models = sorted(comparison.model.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, mechanism in zip(axes, ["independent", "burst"], strict=True):
        for i, arm in enumerate("ABC"):
            d = (
                comparison[
                    (comparison.mechanism == mechanism)
                    & (comparison.rate == 0.5)
                    & (comparison.arm == arm)
                ]
                .set_index("model")
                .reindex(models)
            )
            ax.barh(
                np.arange(9) + (i - 1) * 0.24, d.macro_f1, height=0.22, color=COLORS[arm], label=arm
            )
        ax.set(
            yticks=np.arange(9),
            yticklabels=models,
            xlim=(0, 1.02),
            xlabel="Take-equal pooled Macro-F1",
            title="50% " + mechanism,
        )
    axes[0].legend(frameon=False, ncol=3)
    save(
        fig,
        "F5_model_comparison",
        "All nine frozen model families; equal model/corruption "
        "seed means. No test-driven model selection.",
        "CONSOLIDATED_RESULTS.csv; rate=0.5",
    )

    geometry = archive_csv("REALIZED_LOSS_BUDGETS.csv")
    temporal = archive_csv("TEMPORAL_AVAILABILITY.csv")
    select_g = geometry[(geometry.mechanism == "burst") & (geometry.rate == 0.5)].groupby("arm")
    select_t = temporal[(temporal.mechanism == "burst") & (temporal.rate == 0.5)].groupby("arm")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for ax, values, label in [
        (
            axes[0],
            select_g.mean_causal_window_point_retention_vs_clean.mean(),
            "Window points / clean",
        ),
        (axes[1], select_t.mean_available_observations.mean(), "Observations per 2 s window"),
        (axes[2], select_t.mean_maximum_export_gap_ms.mean(), "Maximum export gap (ms)"),
    ]:
        ax.bar(list("ABC"), values.reindex(list("ABC")), color=list(COLORS.values()))
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    fig.suptitle("50% burst32: observed geometry and temporal availability")
    save(
        fig,
        "F6_geometry_availability",
        "Equal take/seed means. Repeated causal-window point "
        "counts are not unique physical returns. Receipt-time gaps are timing proxies.",
        "phase009/REALIZED_LOSS_BUDGETS.csv; TEMPORAL_AVAILABILITY.csv; burst,0.5",
    )

    selective = archive_csv("SELECTIVE_AGGREGATES.csv")
    cal = archive_csv("CALIBRATION_TRANSFER_AGGREGATES.csv")
    curves = archive_csv("RISK_COVERAGE_RESULTS.csv")

    def main_condition(d):
        return d[(d.model == "P1") & (d.mechanism == "burst") & (d.rate == 0.5) & (d.arm == "C")]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    t = main_condition(selective)
    t = t[t.method == "msp"].sort_values("calibration_target")
    axes[0].plot(t.calibration_target, t.coverage, "o-", color="#0072B2", label="Actual coverage")
    axes[0].plot(t.calibration_target, t.risk, "s--", color="#D55E00", label="Selective risk")
    axes[0].plot([0, 1], [0, 1], ":", color="gray", label="Coverage target")
    axes[0].set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Frozen calibration target",
        title="Operational MSP thresholds",
    )
    axes[0].legend(fontsize=7, frameon=False)
    rc = main_condition(curves)
    for method, color, style in [
        ("msp", "#0072B2", "-"),
        ("margin", "#D55E00", "--"),
        ("entropy", "#009E73", ":"),
        ("temperature", "#CC79A7", "-."),
    ]:
        line = rc[rc.method == method].groupby("coverage").retrospective_risk.mean()
        axes[1].plot(line.index, line.values, color=color, linestyle=style, label=method)
    axes[1].set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Weighted coverage",
        ylabel="Selective risk",
        title="Retrospective risk–coverage",
    )
    axes[1].legend(fontsize=7, frameon=False)
    data = main_condition(cal).set_index("scaling").reindex(["raw", "temperature"])
    axes[2].bar([0, 1], data.nll, color=["#0072B2", "#CC79A7"])
    axes[2].set(
        xticks=[0, 1],
        xticklabels=["Raw", "Frozen temperature"],
        ylabel="Take-equal NLL",
        ylim=(0, 1.4),
        title="Final-test calibration transfer",
    )
    save(
        fig,
        "F7_reliability_transfer",
        "P1 native C, 50% burst32. Thresholds and temperature "
        "fitted only on 33 mild-loss calibration takes; no refit. Curves descriptive, no risk guarantee.",
        "phase009/SELECTIVE_AGGREGATES.csv; CALIBRATION_TRANSFER_AGGREGATES.csv; RISK_COVERAGE_RESULTS.csv",
    )
    pd.DataFrame(inventory).to_csv(REPORT / "FIGURE_CAPTIONS.csv", index=False)
    doc(
        "FIGURE_INVENTORY.md",
        "# Main-paper figures\n\n"
        + "\n\n".join(
            f"## {x['figure']}\n\n{x['caption']}\n\nSource: {x['source']}.\n\n"
            f"Files: figures/{x['figure']}.pdf (vector) and .png (350 dpi)."
            for x in inventory
        )
        + "\n\nAll generated by scripts/run_phase_010.py; source data unchanged. "
        "Okabe-Ito colors plus labels/markers; zero-based performance axes. "
        "Extensive per-seed, per-class and recording diagnostics are supplementary.",
    )


def manuscript_tables(comparison):
    """Compact display tables; the exhaustive CSVs remain unchanged and supplementary."""
    models = sorted(comparison.model.unique())
    rows = []
    for model in models:
        d = comparison[comparison.model == model]
        clean = float(d[d.mechanism == "clean"].macro_f1.iloc[0])
        row = {"Model": model, "Clean": clean}
        for mechanism, arm, name in [
            ("independent", "C", "Independent50_C"),
            ("burst", "A", "Burst50_A"),
            ("burst", "B", "Burst50_B"),
            ("burst", "C", "Burst50_C"),
        ]:
            value = float(
                d[(d.mechanism == mechanism) & (d.rate == 0.5) & (d.arm == arm)].macro_f1.iloc[0]
            )
            row[name] = value
        row["Clean_minus_Burst50_C"] = clean - row["Burst50_C"]
        rows.append(row)
    compact = pd.DataFrame(rows)
    compact.to_csv(REPORT / "tables/T4_compact_results.csv", index=False)
    spec = pd.read_csv(REPORT / "tables/T3_model_specifications.csv")
    specs = spec[
        [
            "model",
            "instances",
            "trainable_parameters_phase007",
            "frozen_backbone_parameters_phase007",
            "parameters_phase006",
        ]
    ].copy()
    specs.columns = [
        "Model",
        "Instances",
        "Head_params_StageA",
        "Frozen_backbone",
        "Original_params",
    ]
    protocol = pd.DataFrame(
        [
            ("Input", "XYZI;1,024 points/observation;max32 slots"),
            ("Causal windows", "2s horizon;1s stride;3s prefix"),
            ("Test scope", "32 takes;four classes;28 anchors/take"),
            ("Corruptions", "A/B/C;independent or burst32;10/25/50%;five seeds"),
            ("Seeds", "3 model seeds (prior:1);5 corruption seeds"),
            ("Matrix", "960 masks;2,912 take cases;72,800 take/model evaluations"),
            ("Primary", "P1;burst32;50%;A-C;take-equal confusion then mean15pairs"),
            ("Reliability", "Frozen MSP/margin/entropy/temperature;no test fitting"),
        ],
        columns=["Item", "Protocol"],
    )
    risk = pd.read_csv(REPORT / "tables/T5_frozen_thresholds.csv")
    risk = risk[risk.method == "msp"][["calibration_target", "coverage", "risk"]]
    cal = pd.read_csv(REPORT / "tables/T5_calibration_transfer.csv")
    cal = cal[["scaling", "nll", "brier", "ece"]]
    compact_display = compact.rename(
        columns={
            "Independent50_C": "Indep_C",
            "Burst50_A": "Burst_A",
            "Burst50_B": "Burst_B",
            "Burst50_C": "Burst_C",
            "Clean_minus_Burst50_C": "Clean_minus_C",
        }
    )
    display = [
        (
            "T1 Dataset and frozen partition (takes)",
            pd.read_csv(REPORT / "tables/T1_dataset_partition.csv").iloc[:, :7],
        ),
        ("T2 Locked protocol", protocol),
        ("T3 Model specification counts (blank means not applicable)", specs),
        ("T4 Macro-F1: clean and 50% losses; signed clean degradation", compact_display),
        ("T5a P1 native 50% burst32: frozen MSP thresholds", risk),
        ("T5b Same test condition: frozen temperature transfer", cal),
    ]

    def value(x):
        if pd.isna(x):
            return ""
        return f"{x:.6f}" if isinstance(x, float) else str(x)

    def tex_escape(x):
        return x.replace("\\", r"\textbackslash ").replace("_", r"\_").replace("%", r"\%")

    md, tex = [], [r"% Requires booktabs; figures and tables are aggregate evidence only."]
    for title, data in display:
        columns = [str(c) for c in data.columns]
        cells = [[value(x) for x in row] for row in data.itertuples(index=False, name=None)]
        md.append(
            "## "
            + title
            + "\n\n| "
            + " | ".join(columns)
            + " |\n| "
            + " | ".join(["---"] * len(columns))
            + " |\n"
            + "\n".join("| " + " | ".join(row) + " |" for row in cells)
        )
        tex.extend(
            [
                r"\begin{table*}[t]",
                r"\centering\small",
                r"\caption{" + tex_escape(title) + "}",
                r"\begin{tabular}{" + "l" * len(columns) + "}",
                r"\toprule",
                " & ".join(tex_escape(c) for c in columns) + r" \\",
                r"\midrule",
            ]
        )
        tex.extend(" & ".join(tex_escape(x) for x in row) + r" \\" for row in cells)
        tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    doc(
        "MAIN_PAPER_TABLES.md",
        "# Main-paper display tables\n\n"
        + "\n\n".join(md)
        + "\n\nSources: tables/T1-T5; exact selectors in CLAIM_EVIDENCE_MATRIX.csv. "
        "Equal take/seed weighting; all values descriptive. T3 distinguishes frozen-backbone "
        "Stage A counts from original Phase006 parameters; these are not matched-capacity claims. "
        "T1 nominal blocks are not verified independent sessions. T4 reports all frozen families; "
        "complete171mean rows and all seed-level results remain supplementary. "
        "T5 targets are calibration targets, not guaranteed test coverage. No new fitting.",
    )
    (REPORT / "tables/main_paper_tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def numerical_facts(primary):
    facts = {}

    def add(key, value, artifact, selector, column, qualification):
        facts[key] = {
            "value": value,
            "source_artifact": artifact,
            "selector": selector,
            "column_or_operation": column,
            "qualification": qualification,
        }

    for key, value in primary.items():
        if isinstance(value, (float, int)):
            add(
                "primary_" + key,
                value,
                "PRIMARY_RECOMPUTED_PAIRS.csv",
                "all15pairs",
                key,
                "Descriptive equal-pair means/range; no independent population replications",
            )
    for role in pd.read_csv(REPORT / "tables/T1_dataset_partition.csv").itertuples():
        for column in ["takes", "standing", "walking", "sitting", "lying", "nominal_blocks"]:
            add(
                "partition_" + role.role + "_" + column,
                int(getattr(role, column)),
                "tables/T1_dataset_partition.csv",
                "role=" + role.role,
                column,
                "Frozen metadata only; nominal blocks not independently verified sessions",
            )
    complete = read(R1 / "execution_complete.json")
    for key in ["takes", "cases", "model_instances", "evaluations"]:
        add(
            "execution_" + key,
            complete[key],
            "outputs/phase_009/revision_001/execution_complete.json",
            "accepted R1 matrix",
            key,
            "Internal audit; no observations opened in Phase010",
        )
    prior_provenance = read(PREV / "RUN_PROVENANCE.json")
    for key in ["checks", "reference_points"]:
        add(
            "reference_" + key,
            prior_provenance[key],
            "reports/phase_009/RUN_PROVENANCE.json",
            "top level",
            key,
            "Direct reference subset; not a physical sensor certificate",
        )
    for key, number in read(PREV / "RESOURCE_USAGE.json").items():
        if isinstance(number, (int, float)):
            add(
                "resource_" + key,
                number,
                "reports/phase_009/RESOURCE_USAGE.json",
                "top level",
                key,
                "Measured historical execution scope; see resource provenance, not a universal requirement",
            )
    diagnostic = pd.read_csv(REPORT / "VALIDITY_EVIDENCE.csv")
    for row in diagnostic.itertuples():
        add(
            "diagnostic_" + row.intervention,
            float(row.macro_f1),
            "VALIDITY_EVIDENCE.csv",
            f"selected_P1,{row.intervention},{row.condition}",
            "macro_f1",
            "Post-selection validation intervention; not physical translation or verified human segmentation",
        )
    c = archive_csv("CONDITION_COMPARISON.csv")
    for mechanism, rate, arm in [
        ("clean", 0, "clean"),
        ("independent", 0.5, "A"),
        ("independent", 0.5, "B"),
        ("independent", 0.5, "C"),
    ]:
        part = c[(c.model == "P1") & (c.mechanism == mechanism)]
        if mechanism != "clean":
            part = part[(part.rate == rate) & (part.arm == arm)]
        add(
            "P1_" + mechanism + "_" + arm,
            float(part.macro_f1.iloc[0]),
            "reports/phase_009/CONDITION_COMPARISON.csv",
            f"P1,{mechanism},{rate},{arm}",
            "macro_f1",
            "Take-equal pooled confusion then equal seed means",
        )
    for name, fields in [
        ("REALIZED_LOSS_BUDGETS.csv", ["mean_causal_window_point_retention_vs_clean"]),
        (
            "TEMPORAL_AVAILABILITY.csv",
            ["mean_available_observations", "mean_maximum_export_gap_ms"],
        ),
    ]:
        data = archive_csv(name)
        for arm in "ABC":
            part = data[(data.mechanism == "burst") & (data.rate == 0.5) & (data.arm == arm)]
            for field in fields:
                add(
                    arm + "_" + field,
                    float(part[field].mean()),
                    "reports/phase_009/" + name,
                    f"burst,rate0.5,arm{arm}; equal mean across5 masks",
                    field,
                    "Window-repeated operational observations; not unique physical measurements",
                )
    sel = archive_csv("SELECTIVE_AGGREGATES.csv")
    for row in sel[
        (sel.model == "P1")
        & (sel.mechanism == "burst")
        & (sel.rate == 0.5)
        & (sel.arm == "C")
        & (sel.method == "msp")
    ].itertuples():
        for field in ["coverage", "risk"]:
            add(
                f"MSP_target{int(row.calibration_target * 100)}_{field}",
                float(getattr(row, field)),
                "reports/phase_009/SELECTIVE_AGGREGATES.csv",
                f"P1,burst,0.5,C,msp,target{row.calibration_target}",
                field,
                "Frozen operational threshold; mean15pairs; all15 risk denominators defined",
            )
    cal = archive_csv("CALIBRATION_TRANSFER_AGGREGATES.csv")
    for row in cal[
        (cal.model == "P1") & (cal.mechanism == "burst") & (cal.rate == 0.5) & (cal.arm == "C")
    ].itertuples():
        for field in ["nll", "brier", "ece"]:
            add(
                row.scaling + "_" + field,
                float(getattr(row, field)),
                "reports/phase_009/CALIBRATION_TRANSFER_AGGREGATES.csv",
                f"P1,burst,0.5,C,{row.scaling}",
                field,
                "Final test; frozen Phase008 temperature; ECE15bins",
            )
    dev = pd.read_csv(ROOT / "reports/phase_007/CONDITION_COMPARISON.csv")
    add(
        "P1_clean_validation",
        float(dev[(dev.model == "P1") & (dev.condition == "clean")].macro_f1.mean()),
        "reports/phase_007/CONDITION_COMPARISON.csv",
        "P1,clean,all3seeds",
        "mean(macro_f1)",
        "Validation31takes; role and acquisition context differ from test32; no causal attribution",
    )
    dump(REPORT / "MANUSCRIPT_NUMERICAL_FACTS.json", facts)
    return facts


def claims(primary, facts):
    entries = []

    def add(cid, statement, artifact, location, result, scope, limitation, objection, strength):
        entries.append(
            {
                "claim_id": cid,
                "proposed_statement": statement,
                "supporting_experiment": "Frozen Phase009 R1; prior phases only where stated",
                "source_artifact": artifact,
                "exact_table_location": location,
                "numerical_result": str(result),
                "scope": scope,
                "limitation": limitation,
                "reviewer_objection": objection,
                "permitted_claim_strength": strength,
            }
        )

    add(
        "C01",
        "Random point dropout and native packet replay yield markedly different recognition here.",
        "PRIMARY_RECOMPUTED_PAIRS.csv",
        "mean(A_minus_C); range; positive count",
        json.dumps(primary),
        "P1; burst32;50%;H2s;32testtakes;3x5seeds",
        "Single participant/room; seed range not CI",
        "Are these independent replications? No.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C02",
        "Native replay C outperforms fixed-membership B at the primary condition.",
        "PRIMARY_RECOMPUTED_PAIRS.csv",
        "mean(C_minus_B)",
        primary["C_minus_B"],
        "Primary condition only",
        "Bundled point membership/export/causal effects",
        "Does this contradict a universal native penalty? Yes; retain the counter-result.",
        "SUPPORTED",
    )
    add(
        "C03",
        "A/B retained-point budgets match exactly and B/C share packet masks.",
        "supplement/REALIZED_LOSS_BUDGETS.csv",
        "all rows: ab_budget_equal;bc_identical_mask",
        "all true",
        "Audited cases; packet-owner provenance",
        "Matching before downstream processing, not A/C downstream counts",
        "Equal target rates need not imply equal information.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C04",
        "Retained XYZI and applicable provenance match the pinned reference decoder.",
        "reports/phase_009/PIPELINE_VALIDATION.md",
        "56 direct checks; 413941381 compared points",
        "56 checks;413941381 exact XYZI/provenance point comparisons",
        "Prespecified reference subset",
        "Packet/block identity verified; physical firing-channel/timing unverified",
        "Software equivalence does not certify sensor physics.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    for cid, key, text in [
        (
            "C05",
            "B_mean_causal_window_point_retention_vs_clean",
            "B retains about half the clean causal-window point count.",
        ),
        (
            "C06",
            "C_mean_causal_window_point_retention_vs_clean",
            "C has a larger downstream window point budget than A/B.",
        ),
        (
            "C07",
            "C_mean_available_observations",
            "C exports fewer available observations per causal window.",
        ),
        ("C08", "C_mean_maximum_export_gap_ms", "C exhibits larger receipt-time export gaps."),
    ]:
        f = facts[key]
        add(
            cid,
            text,
            f["source_artifact"],
            f["selector"] + ";" + f["column_or_operation"],
            f["value"],
            "50%burst32;equal means",
            "Co-varying decoder/export effects; receipt-time proxies",
            "Can this isolate a temporal causal effect? No.",
            "SUPPORTED_WITH_LIMITATIONS",
        )
    add(
        "C09",
        "Independent losses cause much less P1 degradation than burst32 at 50% in native C.",
        "CONSOLIDATED_RESULTS.csv",
        "model=P1;arm=C;rate=.5;mechanism independent/burst",
        f"independent={facts['P1_independent_C']['value']}; burst={primary['C']}",
        "Frozen P1 comparison",
        "Simulated masks only; realized budgets documented",
        "Not a natural network-loss model.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C10",
        "Model ranks depend on mechanism; V1/V2 superiority is not established.",
        "supplement/MODEL_RANKINGS.csv; supplement/MODEL_PAIRED_CONTRASTS.csv",
        "all mechanism/rate/arm rows; P5-P1 and trust-grud contrasts",
        "All signs and seed ranges retained",
        "Nine families,25instances",
        "Different training histories/capacities; no equivalence inference",
        "Were models selected using test? No frozen family was replaced.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C11",
        "Frozen MSP calibration coverage targets do not transfer to severe native packet losses.",
        "tables/T5_frozen_thresholds.csv",
        "method=msp;calibration_target=.5/.7/.9;coverage,risk",
        json.dumps({k: v["value"] for k, v in facts.items() if k.startswith("MSP_")}),
        "P1,C,burst32,50%",
        "Equal mean seed risks, not pooled conditional risk or guarantee",
        "Target coverage is not attained test coverage.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C12",
        "Frozen temperature improves severe-loss NLL but leaves substantial calibration error.",
        "tables/T5_calibration_transfer.csv",
        "raw/temperature;nll,ece",
        f"NLL {facts['raw_nll']['value']} to {facts['temperature_nll']['value']}; "
        f"ECE={facts['temperature_ece']['value']}",
        "Final-test transfer; Phase008 fit only",
        "Not a new calibration method; no risk bound",
        "Do not confuse fitting results with test results.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C13",
        "Clean test performance exceeds clean validation performance.",
        "supplement/DEVELOPMENT_TEST_CONTEXT.csv",
        "P1;role=validation/test;macro_f1",
        f"validation={facts['P1_clean_validation']['value']};test={facts['P1_clean_clean']['value']}",
        "31validation vs32testtakes;clean",
        "Different block contexts; not a causal explanation",
        "Shortcut or easy held-out block? Plausible; not proven.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C14",
        "Historical diagnostics show sensitivity to centered coordinate shifts and contextual information.",
        "reports/phase_007/SHORTCUT_DIAGNOSTICS.csv",
        "category=selected_P1;condition=clean;intervention original/shift/background;mean over seeds",
        "Exact diagnostic values reproduced in VALIDITY_EVIDENCE.csv",
        "Post-selection validation interventions only",
        "Not physical sensor relocation; proxy not human ground truth; matched random removal essential",
        "Are spatial shortcuts proven? No; sensitivity and unresolved confounding only.",
        "EXPLORATORY",
    )
    add(
        "C15",
        "The final matrix excludes the preserved first-attempt predictions.",
        "NUMERICAL_CORRECTION_AUDIT.md;PREDICTION_HASHES.json",
        "R1accepted/R0excluded; archived confusion input",
        "2912accepted;456excluded;5complete+partial6th first-attempttakes",
        "Implementation correction before aggregate inspection",
        "Initial test exposure occurred; not a single uninterrupted run",
        "Could restart be outcome-selected? Recorded rationale is precision contract; no frozen parameter changes.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    add(
        "C16",
        "No whole evaluation window is empty in the accepted matrix.",
        "supplement/TEMPORAL_AVAILABILITY.csv",
        "all91conditions;empty_frequency,attainable_coverage",
        "empty_frequency=0;attainable_coverage=1",
        "Empirical accepted matrix",
        "Partial observation losses occur; empty fallback only software/synthetic evidence",
        "Cannot claim measured robustness to wholly missing windows.",
        "SUPPORTED_WITH_LIMITATIONS",
    )
    for cid, statement, objection in [
        (
            "N01",
            "LiDAR-Trust V1 or V2 is a superior HAR architecture.",
            "Negative development and test results contradict this framing.",
        ),
        (
            "N02",
            "B/C isolates only temporal loss.",
            "Membership, point counts, clipping, export policy and timing change together.",
        ),
        (
            "N03",
            "This is the first packet-aware or sensor-aware robustness benchmark.",
            "Targeted comparison is not exhaustive priority evidence.",
        ),
        (
            "N04",
            "Results generalize across people, rooms or real network failures.",
            "Only one annotated participant/room and simulated deletion.",
        ),
        (
            "N05",
            "Confidence thresholds guarantee deployment safety or distribution-free risk.",
            "Coverage shifts and observed risk contradict a guarantee.",
        ),
        (
            "N06",
            "Near-equal P1/P5 means demonstrate equivalence.",
            "No prespecified equivalence design or independent population replication.",
        ),
        (
            "N07",
            "Lying recognition is fall-event detection.",
            "Static activity labels do not annotate falls.",
        ),
    ]:
        add(
            cid,
            statement,
            "LIMITATIONS.md;NOVELTY_MATRIX.csv;NEGATIVE_RESULTS.md",
            "see cited sections",
            "Not established",
            "Outside evidential scope",
            objection,
            objection,
            "NOT_SUPPORTED",
        )
    pd.DataFrame(entries).to_csv(REPORT / "CLAIM_EVIDENCE_MATRIX.csv", index=False)


def documentation(primary, facts, integrity):
    val = lambda key: facts[key]["value"]  # noqa: E731
    p = primary
    doc(
        "PRIMARY_ENDPOINT_VERIFICATION.md",
        f"""# Independent primary endpoint verification

Input: accepted Phase009 ZIP, SHA-256 `{EXPECTED}`, not loose first-attempt predictions.
The complete internal hash manifest and detached checksum are verified before reading.
For each of 3 model seeds and 5 corruption seeds, rebuild each four-by-four A/B/C matrix
from `CONFUSION_MATRICES.csv`, selected by P1, burst, rate=0.5. Each matrix totals 32
take-equivalent observations. The stored cells already contain inverse-anchor-count
weights; do not reweight them again. Compute F1_k=2*M_kk/(row_k+column_k), undefined
class scores zero; average the four fixed classes. Subtract C from A inside each pair;
then average the 15 paired contrasts. This is not average per-take F1 or pooled-seed F1.

Independent closed-form code in run_phase_010.py does not import Phase009 metric code.
All 45 arm scores and 15 differences reconcile to archived paired results within 2e-15.
Full recomputed rows: PRIMARY_RECOMPUTED_PAIRS.csv. Means: A={p["A"]:.12f},
B={p["B"]:.12f}, C={p["C"]:.12f}; A-C={p["A_minus_C"]:.12f}.
Range [{p["minimum"]:.12f},{p["maximum"]:.12f}], positive {p["positive_pairs"]}/15.
These are descriptive seed ranges, not population confidence intervals or independent people.
P1, burst32, 50% target, H2s and equal take/seed weighting match the frozen Phase008
PRIMARY_ENDPOINT_AMENDMENT.md and FROZEN_INFERENCE_SPEC.json. No endpoint amendment here.
""",
    )
    doc(
        "MECHANISTIC_SYNTHESIS.md",
        f"""# Mechanistic synthesis

A removes random individual points with B-matched retained-point budgets while keeping
clean scan/export membership. B removes points belonging to deleted MSOP packets within
clean membership/export timing. C removes the same MSOP packet mask and replays the pinned
decoder, retaining DIFOP. A/B equality is before downstream processing and was also
audited for sampled inputs; B/C masks are byte-identical. Retained XYZI values are
unchanged, with packet/block/software channel-index provenance retained. Physical
laser-channel identity and firing times are not independently verified.

At the primary condition, A-B={p["A"] - p["B"]:.9f}, C-B={p["C_minus_B"]:.9f}.
Window point retention/clean is B={val("B_mean_causal_window_point_retention_vs_clean"):.9f}
and C={val("C_mean_causal_window_point_retention_vs_clean"):.9f}. These are averages of
operational ratios, with repeated overlapping-window points; not unique physical returns.
Thus A and C do not have identical downstream point budgets.
Available observations/window: B={val("B_mean_available_observations"):.6f},
C={val("C_mean_available_observations"):.6f}. Mean maximum export gap:
B={val("B_mean_maximum_export_gap_ms"):.6f}ms,
C={val("C_mean_maximum_export_gap_ms"):.6f}ms, using packet-host receipt proxies.

Native scan merging is measured from point-supported clean/native block membership;
it is not inferred from segment-count subtraction. Native callback emission and the
frozen 195ms export policy alter membership and observed scan availability. Causal
clipping excludes point receipts outside the 2s horizon and future context. Sampling,
centering, scan merging and exports can jointly contribute to C outperforming B.
Neither a universal native penalty nor a uniquely temporal causal effect is established.
The pinned decoder and export policy are part of the measured mechanism, not universal
physical sensor behavior. Exact totals and paired-native reference field semantics are
preserved in supplement/TEMPORAL_AVAILABILITY.csv and Phase009 TABLE_SCHEMA_NOTES.md.

Burst32 selects aligned 32-consecutive-MSOP blocks; neighboring deleted blocks can
coalesce and a final block can be shorter. Realized loss/run/time-span measurements
remain in the supplement; target rate is not silently substituted for realized loss.
The Phase009 direct reference checks and independent count audit remain unchanged.
""",
    )
    doc(
        "CALIBRATION_SYNTHESIS.md",
        f"""# Frozen calibration transfer and selective reliability

Phase008 fitted one temperature per frozen model/seed and shared score thresholds on
33 calibration takes: clean and independent10%/25% only, corruption domain8080201.
Targets50/70/90% were calibrated using equal-condition/equal-take weights and complete
score-tie inclusion. Test labels were not used in fitting, threshold selection or
confidence inputs. Phase009 tested all frozen settings without refitting. Calibration
fit metrics remain in Phase008 and are not reported as independent final-test metrics.

P1, native C, 50% burst32, final-test MSP:

| Calibration target | Actual coverage | Selective risk |
|---|---:|---:|
| 0.50 | {val("MSP_target50_coverage"):.6f} | {val("MSP_target50_risk"):.6f} |
| 0.70 | {val("MSP_target70_coverage"):.6f} | {val("MSP_target70_risk"):.6f} |
| 0.90 | {val("MSP_target90_coverage"):.6f} | {val("MSP_target90_risk"):.6f} |

Equal means over the15seed pairs; all15 risks are defined for these MSP rows.
Risk is conditional misclassification among accepted windows, not one minus MacroF1.
Coverage includes every eligible window in its denominator. Globally, risk is undefined
if a seed accepts nothing; conditional-defined means and defined-seed counts are retained,
and an unconditional seed mean is not fabricated by silently dropping undefined risks.

Final-test NLL: raw {val("raw_nll"):.6f}, temperature {val("temperature_nll"):.6f}.
ECE after temperature {val("temperature_ece"):.6f}, using15 equal-width bins; Brier is
the sum of squared errors over classes. Complete rows in tables/T5* and supplement.
Temperature is frozen from Phase008, not re-optimized on severe losses.

MSP, top-two margin, negative entropy and temperature MSP are compared. Retrospective
risk-coverage curves rank observed test confidence after evaluation; they do not replace
operational frozen thresholds. AURC includes whole score-tie groups with right-step
integration, no oracle label ordering. Partial AURC is unnormalized on the shared
attainable coverage domain. All whole windows are nonempty here, so this domain is
[0,1] and partial/full AURC coincide empirically. Partial observation loss still occurs.
Empty-window uniform fallback/abstention has synthetic/software validation only.
No distribution-free, conformal, selective deployment-risk or safety guarantee follows.
""",
    )
    doc(
        "NUMERICAL_CORRECTION_AUDIT.md",
        """# First-attempt exposure and R1 precision correction

The final benchmark was not one uninterrupted attempt. The original Phase009 attempt
read test data, completed five takes and persisted additional cases from a partial
sixth: 456 prediction files. These initial exposures and excluded predictions remain
unchanged in outputs/phase_009/predictions, along with its source lock and original
runner snapshot. They are hashed separately in PREDICTION_HASHES.json, with private
path mapping under outputs/phase_010. No exclusion hides this initial exposure.

A shared float32 output buffer unnecessarily rounded Random Forest float64 log
probabilities relative to the Phase008 contract. Code inspection identified the issue
before aggregate recognition scores or the primary contrast were inspected to choose
the correction, as recorded contemporaneously in Phase009 SOURCE_REVISION.md.
R1 restores a float64 buffer; float32 neural values are exactly representable in it.
RF assignments assert equality with direct sklearn output; uniform fallback is
log(0.25) in float64. Synthetic shared/unshared parity and empty handling were checked
before the restarted R1 invocation read captures.

All 32 takes and all 2912 cases were restarted in revision_001. No architecture,
weights, temperature, threshold, seed, partition, condition or primary estimand changed.
Invocation-local 'test_not_opened_yet' flags do not erase original test exposure.

Phase010 reads only the accepted archive's confusion/aggregate tables for the endpoint;
those bytes reconcile with the independently verified Phase009 R1 tables. The Phase009
independent metrics verifier recomputed all2275confusions from R1 predictions only.
Phase010 verifies that provenance, counts all2912 R1 predictions/32complete markers,
hashes them separately from all456 excluded files, and confirms frozen model hashes.
There is no concatenation or fallback to the original prediction directory. This is
an auditable exclusion following an implementation correction, not a claim of no exposure.
""",
    )
    validity = """# Reviewer-oriented validity audit

| Threat | Verified observation / evidence | Interpretation and permitted scope |
|---|---|---|
| Participant and room | One annotated participant, one room; dataset audit and partition feasibility | Verified limitation; no cross-person, cross-room or population claim. |
| Acquisition order | Date/activity runs are imbalanced; historical supervised order/date probe 0.590580 clean MacroF1 | Plausible confounding; not proof identifiers entered recognition. Metadata probes remain isolated. |
| Absolute position | Historical absolute-position probe 0.518623 clean; centered coordinate interventions reduce P1 validation performance | Evidence of available context and coordinate sensitivity, not proof of a unique spatial shortcut. |
| Persistent scene | P1 background-proxy-only validation 0.799914 vs original 0.834218; proxy retains92.90% of points | Proxy is not verified foreground. Proxy removal and count-matched random deletion both collapse scores; furniture causation is unproven. |
| Nominal block dependence | Fixed chunks within activity runs, one held-out nominal block per class, one-take boundary purge | Purge removes immediate adjacency, not longer dependence; blocks are not certified independent sessions. Strict whole-run four-class splitting infeasible with these data. |
| Clean test near-perfect | P1 clean test0.996279 vs clean validation0.834218 | Confirmed difference, not evidence that test is harder or generalization improved. Easier block contexts, pose/scene/order correlations are plausible explanations; no new test intervention conducted. |
| Channel and timing | Packet/block/software-index provenance exact; host packet receipt used | Physical firing channel and per-point firing times unverified; no beam-failure or hardware-timing claim. |
| Loss realism | Packet deletions generated independently or using frozen burst32 blocks | Simulated stress tests, not naturally measured network loss or fitted fault distribution. |
| Decoder/export | Pinned decoder scan membership, callback policy and195ms export selection | Software-dependent operational results; do not infer universal sensor behavior. |
| Statistics | Overlapping2s windows, variants and3x5seed pairs reuse same32takes | Descriptive variation; no participant-level p-values, confidence intervals or equivalence. |
| Selection/history | Extensive development and calibration preceded test; R0 exposure and restart documented | No test-driven model updates, but implementation correction and history must be disclosed. |
| Labels | Four activity labels include lying | No fall-event annotations; lying must not be called a fall. |

Evidence versus hypotheses is explicit: the numerical performance and software checks
are observations; causal spatial/context explanations remain hypotheses. Development
diagnostics used different fixed physical batch sizes from operational inference, so
their clean scores are contextual diagnostics rather than exact inference parity tests.
See VALIDITY_EVIDENCE.csv for exact diagnostic group means and source row selectors.
No new test-driven centering, scene removal, label probing or condition selection occurs.
"""
    doc("THREATS_TO_VALIDITY.md", validity)
    doc(
        "REVIEWER_OBJECTIONS.md",
        """# Anticipated reviewer objections and bounded responses

1. **Only one person and one room?** Yes. Present a controlled context-conditional
   measurement study, not a general HAR benchmark population. Dataset scale counts takes.
2. **Why near-perfect clean test?** The independently checked score is real in this
   partition. Validation was materially lower. Block contexts and shortcuts are plausible;
   no evidence identifies a sole cause. Do not conceal the gap or tune after test access.
3. **Is A/C simply a point-count effect?** A/B matches counts and B/C shares masks;
   native downstream A/C counts differ. The observed total difference cannot be called
   an isolated temporal effect or a perfectly information-matched A/C comparison.
4. **C beats B: contradiction?** It contradicts a universal native penalty. Preserve it
   as a main result and quantify membership, count and availability changes together.
5. **What is novel?** Packet streaming, corruption taxonomies, sensor-aware simulation,
   GRU-D and calibration already exist. Incremental contribution is the controlled
   packet/decoder/export measurement and frozen confidence-transfer evidence here.
6. **V1/V2 not superior?** Correct. Benchmark contribution does not require architecture
   superiority. All null/negative results and capacities/training histories remain.
7. **Are 15 pairs independent experiments?** They quantify algorithm/mask sensitivity
   on the same takes. They are neither independent people nor population uncertainty.
8. **First-attempt exposure?** Five completed takes and partial sixth;456files preserved.
   Precision correction and full R1 restart disclosed; no frozen scientific choice changed.
9. **Real sensor losses?** Deletions are synthetic. Provenance validates software mapping,
   not physical channels/firing times, naturally occurring faults or deployment safety.
10. **Can others reproduce?** Internal code/config/hash chain is available. Public raw,
    participant derivatives/checkpoints and third-party redistribution require a specific
    release review; internal author permission is already confirmed and not reopened.
""",
    )
    doc(
        "LIMITATIONS.md",
        """# Limits on manuscript claims

Read THREATS_TO_VALIDITY.md and the claim matrix as part of every reported conclusion.
One annotated person/room; acquisition confounding and dependence; full-scene contextual
geometry; no independent human segmentation; overlapping windows; simulated fault masks;
pinned decoder/export policy; receipt-time proxies; unverified physical channels/timing;
development model selection and documented initial test exposure; no new datasets or
external weights; no deployment trial. No pure B/C temporal causation, A/C information
equivalence, neural superiority, equivalence test, population significance, fall-event
detection, first-benchmark priority or risk/safety guarantee. Public release is separate.
""",
    )
    doc(
        "NEGATIVE_RESULTS.md",
        """# Null, negative and contradictory evidence retained

V1 compact Trust did not establish superiority in development or the final test;
matched/strong backbones and feature aggregation explain more than an unsupported
new architecture claim. P5 has near-P1 severe native means with mixed paired signs;
this is not equivalence or superiority. All models and all seed results stay in the
supplement. P1 remains the prespecified primary model regardless of test rank.

C outperforms B at the primary condition despite A outperforming C. This excludes a
universal additional native replay penalty and prevents a purely temporal interpretation.
Independent losses often change performance little; per-condition negative degradation
(improvement over clean) remains signed, not clamped. The prior's flat MacroF1=0.1 is
low competence, not useful robustness. Per-class behavior, especially walking under
severe burst loss, is heterogeneous and is reported with absolute recalls/degradations.

Frozen MSP coverage targets fail to transfer to severe native losses. Temperature
improves average NLL but leaves substantial ECE/risk. No whole window is empty in this
matrix, so whole-window fallback and different attainable-domain behavior are not
empirically tested beyond synthetic/software checks. Diagnostic proxy removal also
resembles count-matched random removal: it does not isolate furniture dependence.
No result is omitted because it is null, negative or inconsistent with expectations.
""",
    )
    doc(
        "FINAL_SCIENTIFIC_CONTRIBUTIONS.md",
        """# Final scientific contributions

1. A controlled measurement protocol links retained XYZI to actual captured packet/block
   ownership and separates count-matched point deletion, fixed-membership packet deletion
   and native replay under a pinned decoder/export policy.
2. A frozen context-conditional HAR benchmark quantifies the gap between point dropout
   and packet replay while retaining the important opposite-direction C-versus-B result.
3. Operational geometry/scan/export/causal-availability measurements delimit mechanistic
   interpretation rather than treating nominal target loss as identical information.
4. Frozen mild-loss calibration is tested under independent and severe burst shifts;
   coverage/risk transfer failures accompany recognition results.
5. Transparent negative architecture findings, initial numerical correction/exposure,
   exact evidence links and integrity manifests support an internally reproducible study.

These are measured scoped contributions. They are not an invention of attention,
GRU-D, selective prediction, calibration, packet streaming or sensor-aware corruptions.
The novelty checkpoint is targeted and cannot establish exhaustive first priority.
""",
    )
    doc(
        "MANUSCRIPT_OUTLINE.md",
        """# Manuscript outline and evidence routing

Provisional title: **Beyond Random Point Dropout: A Packet-Aware Robustness Benchmark
for LiDAR-Based Human Activity Recognition.**

1. Abstract: controlled measurement motivation; primary effect; C>B counter-result;
   limited participant/room scope. Use C01/C02/C11/C13, never architecture superiority.
2. Introduction: point loss can differ from packet-native reconstruction. State scoped
   contributions and existing sensor-aware/streaming/calibration work (novelty matrix).
3. Related work: 11 closest verified references; reuse 81-work catalogue, no priority claim.
4. Dataset and protocol: T1/T2, F1; take partitions, embargo and within-run limitations.
5. Methods: F2; A/B count match, B/C shared mask, pinned decoder, causal input and metric.
6. Reproducibility and locking: weights/normalizer/calibration lock, source hashes,
   numerical correction disclosure and all initial test exposure; no one-pass claim.
7. Primary results: T4 and F3; exact paired estimand, absolute A/B/C and descriptive range.
8. Mechanistic and model findings: F4-F6; C>B, downstream counts/exports, all ranks,
   per-class and seed/recording variation supplementary. No isolated temporal causation.
9. Reliability: T5/F7; separate calibration-fit from final-test transfer, frozen
   thresholds versus retrospective curves, undefined risks and domain conventions.
10. Discussion/limitations: validity audit, development/test gap, contextual shortcuts,
    one room/person, simulated loss, software dependence and negative method results.
11. Conclusion: controlled packet-aware evaluation matters in this measured context;
    no population, hardware-failure, first-priority or safety guarantee.

Supplement: full condition/seed/class/recording/block tables, mask run diagnostics,
source and environment manifests, claim matrix, exact numerical ledger and restart audit.
No manuscript submission or resource publication occurs in Phase010.
""",
    )
    doc(
        "TABLE_INVENTORY.md",
        """# Main and supplementary tables

T1_dataset_partition.csv: dataset/role/class/take/nominal-block counts; purged metadata only.
T2_protocol.csv: exact frozen configuration, horizons, rates, seeds, fallback and locks.
T3_model_specifications.csv: all9families/25instances, architecture role and exact seeds;
parameter counts only where comparable Phase007 entries exist; no missing count invented.
T4_primary_secondary.csv: all171 model/condition mean rows, absolute MacroF1, balanced
accuracy, accuracy, signed clean degradation and empty frequency. Main text can display
the prespecified severe comparison while the full table remains available.
T5_frozen_thresholds.csv and T5_calibration_transfer.csv: P1 primary-condition reliability
for all frozen methods/scalings and targets. No test-fit metric substituted.
PRIMARY_RECOMPUTED_PAIRS.csv: all15paired primary results; main figure source.

All CSVs are scientific machine-readable tables, not editable forecast workbooks.
Supplementary source tables are copied byte-identically from Phase009: full seed scores,
contrasts, per-class metrics/degradation/coverage, recording accuracy distributions and
paired differences, nominal blocks (not independent sessions), seed sensitivity, AURC,
realized budgets/run lengths and temporal availability. Original null/negative signs and
undefined-risk conventions are retained. Source selectors and columns are recorded in
CLAIM_EVIDENCE_MATRIX.csv and MANUSCRIPT_NUMERICAL_FACTS.json. Rounded manuscript values
must be generated from the ledger; archive/source values retain full precision.
""",
    )
    doc(
        "RELEASE_READINESS.md",
        """# Internal reproducibility versus public release

Internal research use remains CONFIRMED_BY_PROJECT_LEADER for its previously confirmed
dataset processing, applicable consent/institutional conditions and internal software
scope. Do not request general author permission again or invent certificates/licences.
This audit identifies release conditions, not new blockers for authorized internal work.

| Item | Internal status | Before submission/public release |
|---|---|---|
| Scientific aggregate manuscript | Evidence consolidated, claims bounded | Research-team approval of final text, contributions/authorship and permitted aggregate disclosure; Phase010 does not authorize submission. |
| Raw PCAP/original PCD | Preserved local resources | Obtain specific redistribution scope and applicable participant/data-owner/institutional clearance; no public grant established here. |
| Participant-level derivatives/predictions | Local detailed evidence only | Determine consent, re-identification and institutional disclosure conditions for the exact proposed content; no general clearance inferred. |
| Checkpoints/learned artefacts | Internally usable and hashed | Determine whether release conveys participant information and whether grant covers redistribution; no permission inferred from training authorization. |
| Reference decoder/third-party software | Reviewed pinned internal execution authorized | Check actual licence and distribution terms for the exact code/dependencies; internal permission is not a software redistribution licence. |
| Project code/configs/aggregate figures | Sanitized internal review bundle prepared | Team approval plus dependency attribution/licence review before public distribution. |
| Ethics/consent statements | Project-leader attestation accepted for actual internal scope | Use accurate institutional wording and actual approvals only; an unknown approval identifier must remain unknown. |

No upload, submission, public repository, redistribution or renewed general author
authorization request occurs. Public readiness is conditional; internal manuscript-writing
readiness is independent. No acceptance at any journal tier is guaranteed.
""",
    )
    doc(
        "SCIENTIFIC_DECISION.md",
        """# Scientific decision

READY_FOR_MANUSCRIPT_WRITING

Primary characterization: Clear descriptive mechanism-dependent difference.
The accepted endpoint independently reconciles; negative and contradictory findings,
history and validity limits are explicit. The contribution is a controlled measurement
framework and context-conditional robustness study, not a superior recognition model.
Readiness concerns writing only, not publication, submission, public release or journal
acceptance. Stop after Phase010; Phase011 requires new scientific authorization.
""",
    )
    doc(
        "HANDOFF.md",
        """# Handoff

Use MANUSCRIPT_OUTLINE.md, CLAIM_EVIDENCE_MATRIX.csv and the numerical ledger as the
writing contract. Main-paper figures F1-F7 and tables T1-T5 are ready for team review;
full diagnostic tables remain supplementary. Cite the precise reviewed reference edition.
Keep the C>B finding, development/test gap, scoped population, initial test exposure,
float64 correction and all negative architecture results. Do not relabel lying as falls.
No experimental rerun is needed for manuscript writing. Existing commands in the
reproduction guide are documentation for a separately authorized reproduction only.
Do not run training, recalibration, new test conditions, purged access or Phase011.
No submission or public release was performed or authorized by this handoff.
""",
    )
    doc(
        "REPORT.md",
        f"""# Phase 010 - Synthèse scientifique finale

Décision : **READY_FOR_MANUSCRIPT_WRITING**.

Le projet est prêt pour la rédaction d'un manuscrit centré sur un cadre de mesure et
d'évaluation de robustesse. Aucune supériorité de LiDAR-Trust V1/V2 n'est revendiquée.
La phase consolide les preuves existantes ; aucun entraînement, recalibrage, décodage,
changement de partition ou nouveau choix expérimental sur le test n'a été réalisé.

## Vérification indépendante du résultat principal

L'archive approuvée de la phase 009 a été vérifiée :103entrées,102empreintes internes,
empreinte détachée, absence d'erreur CRC et rapport identique. Le critère est recalculé
directement depuis ses matrices de confusion, sans importer le calcul métrique initial.
Il conserve P1, rafales de32paquets, perte cible50%, fenêtres causales2s, pondération
égale des32prises puis moyenne des3graines de modèle et5graines de corruption.

Macro-F1 moyen : A={p["A"]:.9f}, B={p["B"]:.9f}, C={p["C"]:.9f}.
Le contraste A-C vaut **{p["A_minus_C"]:.9f}**, plage descriptive
[{p["minimum"]:.9f},{p["maximum"]:.9f}], positif dans15paires sur15.
Toutes les valeurs par paire concordent à2e-15près avec les résultats archivés.
Ces graines ne représentent ni15personnes indépendantes ni un intervalle de confiance.
La caractérisation reste : **différence descriptive nette selon le mécanisme**.

## Interprétation des mécanismes

A/B partage exactement le budget de points retenus ; B/C partage le masque de paquets.
Les XYZI retenus et leur provenance logicielle ont été contrôlés contre le décodeur figé.
Cependant C dépasse B de **{p["C_minus_B"]:.9f}**. Ce contre-résultat demeure central.
Les budgets moyens par fenêtre rapportés au propre sont B=0,499809 et C=0,726105 ;
les observations disponibles valent respectivement8,844 et6,652. Fusion des scans,
callbacks, exports, découpage causal et disponibilité des points changent ensemble.
A/C ne compare donc pas des budgets opérationnels identiques, et B/C n'isole pas
une cause temporelle unique. Les effets sont dépendants du décodeur/export figés.

## Résultats secondaires et fiabilité

Les performances absolues, dégradations signées, classes, classements, variations
entre prises/blocs nominaux/graines et résultats négatifs sont conservés en tables.
Les pertes indépendantes sont nettement moins pénalisantes que les rafales sévères
pour P1 dans ce contexte. Les écarts P1/P5 ne démontrent ni supériorité ni équivalence.

Pour P1,C,rafales50%, les seuils MSP gelés visant50/70/90%en calibration donnent
des couvertures test0,092411/0,241295/0,579985 et des risques0,038398/0,059805/0,192753.
La température apprise auparavant réduit la NLL test de1,201077 à1,084252 ; l'ECE reste
0,176984. Aucune garantie de risque ou de sûreté en déploiement n'en découle. Les
résultats de calibration et ceux du test restent séparés. Toutes les fenêtres entières
sont non vides ici ; les pertes partielles sont mesurées et le repli vide a été testé
logiciellement. Les courbes rétrospectives ne remplacent pas les seuils opérationnels.

## Audit critique et historique

Une seule personne annotée et une salle, dépendance possible entre blocs nominaux,
ordre d'acquisition, position et géométrie persistante limitent toute généralisation.
P1 obtient0,834218 en validation propre contre0,996279 au test propre : cet écart est
documenté, sans lui attribuer une cause démontrée. Les raccourcis restent plausibles,
non établis comme explication unique. Les horaires de réception et indices logiciels
ne certifient pas les instants de tir ni les canaux physiques. Les pertes sont simulées.

La première tentative de phase009 a exposé cinq prises complètes et une sixième
partielle avant correction du tampon float32 affectant Random Forest. Ses456fichiers
restent conservés et exclus ; R1 rétablit float64 et reprend toute la matrice sans
modifier modèle, seuil, graine ou critère. Le benchmark n'est pas présenté comme une
exécution unique ininterrompue. Les2912prédictions finales et les25instances gelées
ont leurs empreintes vérifiées ; aucun résultat exclu n'entre dans la synthèse.

## Contribution, livrables et portée

Le catalogue de81références est réutilisé et11travaux proches sont confrontés de façon
ciblée aux contributions proposées. Corruptions3D, traitement par paquets, GRU-D,
calibration et sélection existent déjà ; aucune priorité absolue n'est revendiquée.
La contribution est le contrôle conjoint paquets/points/décodeur/export et la mesure
de transfert des seuils dans ce protocole HAR. Chaque affirmation majeure dispose
d'un identifiant, d'une source exacte, d'une limite et d'une force permise.

Sept figures principales vectorielles et haute résolution, tables principales et
supplémentaires, guide de reproduction, environnement, empreintes et audit de diffusion
forment le dossier. Les fichiers historiques sont contrôlés inchangés. Les observations
purgées restent fermées. L'autorisation interne demeure confirmée ; publication,
redistribution, soumission et phase011 ne sont pas exécutées. Aucun agrément éthique,
consentement documentaire ou licence logicielle n'est inventé. La décision autorise
la préparation de la rédaction, sans promettre une acceptation éditoriale.
""",
    )
    doc(
        "EXECUTIVE_SUMMARY.md",
        f"""# Executive summary

READY_FOR_MANUSCRIPT_WRITING. Benchmark-first, context-conditional measurement study.
Independent archived-confusion recomputation gives A-C={p["A_minus_C"]:.9f},
range[{p["minimum"]:.9f},{p["maximum"]:.9f}],15/15positive paired seeds.
C exceeds B by{p["C_minus_B"]:.9f}; a pure temporal effect is not identified.
No recognition or calibration update; no purged observation access. Single annotated
participant/room and acquisition dependence limit inference. Initial test exposure,
R1 numerical correction, negative architecture findings and confidence-transfer failure
remain explicit. Seven main figures and five table groups, full supplementary evidence,
claim ledger, targeted novelty check and internal reproduction guide are consolidated.
This decision concerns manuscript writing only; no submission/publication or Phase011.
""",
    )


def reproducibility():
    lock = read(ROOT / "reports/phase_008/FINAL_BENCHMARK_LOCK.json")
    frozen = read(ROOT / "reports/phase_008/FROZEN_MODEL_MANIFEST.json")
    for path, expected in lock["components"].items():
        assert sha(ROOT / path) == expected, path
    for path, expected in read(ROOT / "reports/phase_008/FROZEN_INFERENCE_SPEC.json")[
        "inference_source"
    ].items():
        assert sha(ROOT / path) == expected, path
    assert sha(ROOT / "outputs/phase_005/partition.local.json") == frozen["partition_sha256"]
    assert sha(ROOT / "outputs/phase_006/normalizer.local.json") == frozen["normalizer_sha256"]
    gate = read(R1 / "execution_manifest.json")
    checked = {
        "configs/phase_009.yaml": gate["config_sha256"],
        "src/lidar_debias/development/pipeline.py": gate["replay_sha256"],
        "scripts/native_loss_replay.cjs": gate["bridge_sha256"],
        "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js": gate[
            "decoder_sha256"
        ],
    }
    provenance = read(PREV / "RUN_PROVENANCE.json")
    for section in ["execution_sources", "analysis_sources", "independent_audit_source"]:
        checked.update(provenance[section])
    for path, expected in checked.items():
        assert sha(ROOT / path) == expected, path
    dump(REPORT / "SOURCE_HASHES.json", checked)
    shutil.copyfile(ROOT / "configs/phase_009.yaml", REPORT / "reproducibility/phase_009.yaml")
    for name in [
        "FINAL_BENCHMARK_LOCK.json",
        "FROZEN_INFERENCE_SPEC.json",
        "FINAL_BENCHMARK_PROTOCOL.md",
        "PRIMARY_ENDPOINT_AMENDMENT.md",
        "TEMPERATURE_PARAMETERS.csv",
        "SELECTIVE_THRESHOLDS.csv",
    ]:
        shutil.copyfile(ROOT / "reports/phase_008" / name, REPORT / "reproducibility" / name)
    for name in ["pyproject.toml", "uv.lock"]:
        shutil.copyfile(ROOT / name, REPORT / "reproducibility" / name)
    packages = sorted(
        {
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions()
            if d.metadata["Name"]
        }.items()
    )
    import torch

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "packages": dict(packages),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable",
        "capture_scope": "Phase010 current installed environment; historical Phase009 provenance retained",
        "not_guaranteed": "Identical device arithmetic on other GPU/software stacks",
    }
    dump(REPORT / "reproducibility/ENVIRONMENT.json", environment)
    shutil.copyfile(
        PREV / "RESOURCE_USAGE.json", REPORT / "reproducibility/PHASE009_RESOURCE_USAGE.json"
    )
    shutil.copyfile(
        PREV / "RUN_PROVENANCE.json", REPORT / "reproducibility/PHASE009_RUN_PROVENANCE.json"
    )
    shutil.copyfile(
        PREV / "SOURCE_REVISION.md", REPORT / "reproducibility/PHASE009_SOURCE_REVISION.md"
    )
    doc(
        "REPRODUCIBILITY_GUIDE.md",
        f"""# Independent reproduction guide

## Authorized consolidation (no observations, inference or fitting)

From <PROJECT_ROOT> using the preserved project .venv Python3.12 environment (not the unrelated global interpreter):

```powershell
.venv/Scripts/python.exe scripts/run_phase_010.py
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m ruff check src scripts tests
.venv/Scripts/python.exe scripts/run_phase_010.py --finalize
.venv/Scripts/python.exe scripts/run_phase_010.py --verify-only
```

The default run reads aggregate evidence, frozen metadata, local source/checkpoint/output
bytes for hashes only; no raw capture/PCD loader, classifier evaluation or network client
is invoked. Only the novelty checkpoint used public web sources. No participant data was
transmitted. Finalize requires a recorded PDF inspection before packaging. Re-running
consolidation replaces only Phase010 generated files, never prior phases.

## Exact evidence chain

Accepted Phase009 ZIP SHA256 `{EXPECTED}`. Verify all103entries,102internal hashes,
CRC and detached checksum. The primary is reproduced directly from archived confusion
cells. Current source/decoder/config hashes are in SOURCE_HASHES.json; model file hashes
in MODEL_HASHES.json. Prediction checksums are sanitized in PREDICTION_HASHES.json;
identity/path mapping stays private in outputs/phase_010/prediction_hashes.local.json.
No detailed predictions, captures, human identities, weights or third-party decoder
source are included in this review ZIP. A sanitized review bundle is not a public grant.

Frozen partition SHA256 `{frozen["partition_sha256"]}`; normalizer SHA256
`{frozen["normalizer_sha256"]}`; composite lock `{lock["composite_sha256"]}`.
The historical partition's provisional label is legacy metadata; operational freezing
is established by later authorizations and the Phase008 lock/hash, not silently edited.

## Model/seed/inference contract

Nine families/25instances; exact model seeds in T3 and model manifest. Three neural/RF
seed domains6061001..6061003; prior seed0. Five final packet domains8090101..8090105;
sampling seed6060301. Calibration domain8080201 is separate. Packet RNG, take-dependent
stable seed derivation and point RNG are specified exactly in FROZEN_INFERENCE_SPEC.json.
Physical batch32, frozen BF16 neural evaluation, float64 output buffer/RF precision;
uniform log(0.25) fallback, class0 deterministic argmax, unavailable-window abstention.
Training-only normalizer and clean-training statistics remain frozen. All anchors use
H2s,stride1s,prefix3s,1024points,max32slots; no truncation was permitted in the run.

## Reproducing the historical experimental matrix

This is documentation, not authorization to execute a new experiment. A separately
authorized reproducer must use an isolated copy of the original resources/checkpoints,
reviewed dependencies and pinned decoder; never rerun into the historical directories.
Preserve original bytes, lock hashes and internal governance. The executed R1 launcher is
scripts/run_phase_009.py; auditing/analysis are scripts/audit_phase_009.py,
scripts/analyze_phase_009.py and scripts/verify_metrics_phase_009.py. Do not run the
preparation script into the frozen workspace or manufacture a new lock. Copy configuration,
source and output routing to a fresh audit workspace, verify all locked hashes first,
then reproduce exactly the32testtakes/2912cases, no purged observations. No training,
calibration or model selection is required. Validate direct reference checks, budgets,
mask identity, complete matrix and metrics before comparing the final aggregates.

Node decoder source SHA256 `{gate["decoder_sha256"]}` with receipt-time/membership/export
contracts described in Phase009 PIPELINE_VALIDATION and Phase008 frozen protocol.
Internal permission is not a redistributable software licence. The review bundle does
not include this third-party source or participant raw/derived files.

## Environment and resources

ENVIRONMENT.json records all installed package versions, Python/Node/CUDA/cuDNN/GPU;
pyproject.toml and uv.lock preserve declared package builds. Historical execution
provenance and resource JSON are copied unchanged. Phase009 R1 take-wall sum5936.024s
excludes startup/model loading; replay/preprocessing/inference sub-times may overlap.
CUDA peak allocated2,608,620,032bytes and reserved3,456,106,496bytes are framework
process peaks. Prediction storage153,596,359bytes. Main-process CPU peak was not sampled;
independent audit CPU peak1,826,463,744bytes concerns audit only. Board samples are
point observations, not continuous peaks. R0 completed-take cost890.768s is separately
retained; do not call R1 time total project cost. These are measured requirements on
this environment, not universal runtime/memory promises or full disk requirements.

Source hashes, not an unavailable meaningful Git commit, identify the executed code.
External reproduction and public release remain conditional on precise resource rights.
""",
    )
    # Copy immutable diagnostics used by the validity audit, preserving row-level provenance.
    diagnostic = pd.read_csv(ROOT / "reports/phase_007/SHORTCUT_DIAGNOSTICS.csv")
    diagnostic = diagnostic[diagnostic.category == "selected_P1"]
    diagnostic.groupby(["category", "intervention", "condition"], as_index=False).agg(
        macro_f1=("macro_f1", "mean"), seeds=("seed", "nunique")
    ).assign(source_artifact="reports/phase_007/SHORTCUT_DIAGNOSTICS.csv").to_csv(
        REPORT / "VALIDITY_EVIDENCE.csv", index=False
    )
    return environment


def render_pdfs():
    renderer = shutil.which("pdftoppm")
    assert renderer, "Poppler renderer required for final visual verification"
    (OUT / "pdf_inspection").mkdir(exist_ok=True)
    for pdf in sorted((REPORT / "figures").glob("*.pdf")):
        subprocess.run(
            [
                renderer,
                "-scale-to",
                "1500",
                "-singlefile",
                "-png",
                str(pdf),
                str(OUT / "pdf_inspection" / pdf.stem),
            ],
            check=True,
            capture_output=True,
        )
    return {p.name: sha(p) for p in sorted((REPORT / "figures").glob("*.pdf"))}


def verify_bundle(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert all(".." not in Path(n).parts and not Path(n).is_absolute() for n in names)
        forbidden = {".npz", ".npy", ".pcap", ".pcd", ".pt", ".pkl", ".js", ".cjs"}
        assert all(Path(n).suffix.lower() not in forbidden and ".local." not in n for n in names)
        manifest = z.read("reports/phase_010/FILE_MANIFEST_SHA256.txt").decode()
        listed = set()
        for line in manifest.splitlines():
            expected, name = line.split("  ", 1)
            assert name in names and hashlib.sha256(z.read(name)).hexdigest() == expected, name
            listed.add(name)
        assert listed == set(names) - {"reports/phase_010/FILE_MANIFEST_SHA256.txt"}
        assert all("reports/phase_010/" + name in names for name in REQUIRED)
        assert sum(n.endswith(".pdf") for n in names) == 7
        assert sum(n.endswith(".png") for n in names) == 7
        assert z.read("reports/phase_010/REPORT.md") == (REPORT / "REPORT.md").read_bytes()
        digest = sha(path)
        assert path.with_suffix(".zip.sha256").read_text().split()[0] == digest
        return {
            "passed": True,
            "archive_entries": len(names),
            "internal_hashes_verified": len(listed),
            "crc_errors": 0,
            "mandatory_deliverables": len(REQUIRED),
            "pdf_figures": 7,
            "png_figures": 7,
            "sha256": digest,
            "report_identical": True,
            "no_raw_predictions_weights_or_third_party_source": True,
        }


def finalize():
    inspection = read(OUT / "visual_inspection.json")
    assert inspection["passed"]
    assert all(sha(REPORT / "figures" / n) == h for n, h in inspection["pdf_hashes"].items())
    logs = []
    for command in [
        [sys.executable, "-m", "pytest", "-q"],
        [sys.executable, "-m", "ruff", "check", "src", "scripts", "tests"],
    ]:
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        logs.append("$ " + " ".join(command) + "\n" + run.stdout + run.stderr)
        doc("TEST_RESULTS.txt", "\n\n".join(logs))
        assert run.returncode == 0, "Required checks failed"
    preserve_history()
    verify_previous_archive()
    endpoint_from_archive()
    for name in REQUIRED:
        if name != "FILE_MANIFEST_SHA256.txt":
            assert (REPORT / name).is_file(), name
    sources = [
        ROOT / "scripts/run_phase_010.py",
        ROOT / "scripts/phase_010_novelty.json",
        ROOT / "configs/phase_010.yaml",
        ROOT / "docs/decisions/PHASE_010_AUTHORIZATION.md",
        ROOT / "tests/test_synthesis_phase010.py",
    ]
    files = sorted(
        [p for p in REPORT.rglob("*") if p.is_file() and p.name != "FILE_MANIFEST_SHA256.txt"]
        + sources
    )
    manifest = "\n".join(sha(p) + "  " + p.relative_to(ROOT).as_posix() for p in files) + "\n"
    doc("FILE_MANIFEST_SHA256.txt", manifest)
    archive = ROOT / "artifacts/phase_010_review.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files + [REPORT / "FILE_MANIFEST_SHA256.txt"]:
            z.write(path, path.relative_to(ROOT).as_posix())
    archive.with_suffix(".zip.sha256").write_text(sha(archive) + "  " + archive.name + "\n")
    checked = verify_bundle(archive)
    dump(OUT / "archive_verification.json", checked)
    print(json.dumps(checked))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for folder in [
        REPORT,
        OUT,
        REPORT / "figures",
        REPORT / "tables",
        REPORT / "supplement",
        REPORT / "reproducibility",
    ]:
        folder.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        preserve_history()
        result = verify_bundle(ROOT / "artifacts/phase_010_review.zip")
        dump(OUT / "archive_verification.json", result)
        print(json.dumps(result))
        return
    if args.finalize:
        finalize()
        return
    started = time.perf_counter()
    historical = preserve_history()
    archive = verify_previous_archive()
    pairs, primary = endpoint_from_archive()
    pairs.to_csv(REPORT / "PRIMARY_RECOMPUTED_PAIRS.csv", index=False)
    integrity = prediction_integrity()
    env = reproducibility()
    novelty()
    comparison = tables()
    manuscript_tables(comparison)
    facts = numerical_facts(primary)
    claims(primary, facts)
    documentation(primary, facts, integrity)
    figures(comparison, pairs)
    pdf_hashes = render_pdfs()
    # A second integrity pass brackets the consolidation, including excluded predictions.
    preserve_history()
    status = {
        "status": "READY_FOR_MANUSCRIPT_WRITING",
        "evidence": "Clear descriptive mechanism-dependent difference.",
        "primary_independently_verified": True,
        "primary": primary,
        "history_preserved": True,
        "no_new_experiments": True,
        "no_purged_observations_opened": True,
        "no_submission_or_release": True,
        "stop_after": "010",
        "public_release_authorized": False,
    }
    dump(REPORT / "ACCEPTANCE.json", status)
    dump(
        REPORT / "RUN_PROVENANCE.json",
        {
            "phase": "010",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "authorization_provenance": "CONFIRMED_BY_PROJECT_LEADER",
            "source_archive_sha256": EXPECTED,
            "archive_verification": archive,
            "prediction_integrity": integrity,
            "primary": primary,
            "historical_files_verified": len(historical),
            "pdf_hashes": pdf_hashes,
            "scope": "existing evidence only; local hash reads; no inference, fit or raw observation access",
            "environment": {k: v for k, v in env.items() if k != "packages"},
            "elapsed_seconds": time.perf_counter() - started,
            "code_sha256": sha(ROOT / "scripts/run_phase_010.py"),
            "config_sha256": sha(ROOT / "configs/phase_010.yaml"),
            "novelty_record_sha256": sha(ROOT / "scripts/phase_010_novelty.json"),
        },
    )
    dump(
        OUT / "build_complete.json",
        {"primary": primary, "pdf_hashes": pdf_hashes, "history_verified": len(historical)},
    )
    print(json.dumps(status))


if __name__ == "__main__":
    main()
