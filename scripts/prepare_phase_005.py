"""Lock governance, historical preservation and metadata-only development scope."""
# ruff: noqa: E501 -- authorization templates preserve complete prose.

import csv
import json
from collections import Counter
from pathlib import Path

from lidar_debias.protocol.design import CLASSES, validate_partition
from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    out = ROOT / "outputs/phase_005"
    if (out / "scope_lock.json").exists():
        raise RuntimeError("Scope already locked; do not overwrite")
    historical = {}
    for directory in sorted((ROOT / "reports").iterdir()):
        if directory.name not in {"phase_004_r1", "phase_005"}:
            for path in directory.rglob("*"):
                if path.is_file():
                    historical[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    for path in (ROOT / "artifacts").glob("*"):
        if path.is_file():
            historical[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    write(out / "historical_baseline.json", historical)
    candidate = ROOT / "outputs/phase_004/candidate_assignments.local.csv"
    assert (
        sha256_file(candidate) == "eead8adefc194536e0d4e4d0c3ef138abe2acb0351c96f5c5338422fbb899708"
    )
    rows = [
        r
        for r in csv.DictReader(candidate.open(encoding="utf-8"))
        if r["strategy"] == "acquisition_blocks"
    ]
    pilot = {
        r["row"]["take"]
        for r in json.loads(
            (ROOT / "outputs/phase_003a_r1/selected_take_manifest.json").read_text(encoding="utf-8")
        )["selected"]
    }
    validate_partition(rows, pilot, blockwise=True)
    assert len(rows) == 201
    counts = Counter(r["role"] for r in rows)
    assert counts == dict(train=72, validation=31, calibration=33, test=32, purged=33)
    metadata = {
        r["take"]: r
        for r in csv.DictReader(
            (ROOT / "outputs/phase_001/tables/take_inventory.csv").open(encoding="utf-8")
        )
    }
    ordered = sorted(rows, key=lambda r: int(r["acquisition_order"]))
    embargo = all(
        a["role"] == b["role"]
        or "purged" in {a["role"], b["role"]}
        or metadata[a["take"]]["day"] != metadata[b["take"]]["day"]
        for a, b in zip(ordered, ordered[1:], strict=False)
    )
    assert embargo
    selected = [
        r
        for activity in CLASSES
        for r in sorted(
            [r for r in rows if r["role"] == "train" and r["activity"] == activity],
            key=lambda r: r["take"],
        )[:3]
    ]
    assert len(selected) == 12
    write(out / "partition.local.json", rows)
    write(out / "selected_takes.local.json", selected)
    governance = dict(
        provenance="CONFIRMED_BY_PROJECT_LEADER",
        literal_reply="1",
        question="Confirm consent, institutional conditions and internal software use for all 201 recordings, PCAP reconstruction, simulated corruption, derived observations and HAR training/evaluation?",
        mapped_option="Yes, explicitly confirmed for this full internal scope, without redistribution.",
        confirmed=True,
        scope_recordings=201,
        execution_cap=12,
        consent="Confirmed by project leader attestation; no independent consent certificate invented",
        institution="Project leader confirms applicable institutional conditions; no ethics approval invented",
        software="Internal reviewed reference decoder use confirmed; no software licence or redistribution grant inferred",
        prohibited=[
            "final-test observations",
            "full-scale training",
            "Phase 006",
            "redistribution",
        ],
    )
    write(out / "governance.json", governance)
    config = dict(
        seed=4040001,
        mask_seed=4040101,
        point_seed=5050001,
        conditions=[0, 0.1, 0.25],
        packet_model="independent",
        horizon_ms=2000,
        anchor_start_ms=3000,
        anchor_offsets_ms=[3000, 4000],
        stride_ms=1000,
        points=1024,
        time_steps=32,
        maximum_takes=12,
        selection="Lexicographically first three training take paths per class; no outcomes",
        batch_size=2,
        warmup_steps=1,
        measured_steps=3,
        primary_later="Trust versus strong GRU-D, native 50% burst, take-equal all-anchor Macro-F1",
        statistical_interpretation="Descriptive paired effects; dependence not ignored; no practical margin established",
        calibration="Designated calibration only after architecture/hyperparameter selection; no calibration data in pilot",
    )
    write(ROOT / "configs/phase_005.json", config)
    validation = dict(
        pass_all=True,
        counts=dict(counts),
        total=201,
        unique_takes=True,
        class_support=True,
        exploratory_train_or_purged=True,
        block_exclusivity=True,
        adjacent_cross_role_embargo=embargo,
        source_candidate_sha256=sha256_file(candidate),
        test_observations_accessed=False,
        selected_count=12,
        selected_class_counts=dict(Counter(r["activity"] for r in selected)),
    )
    for phase in ["phase_004_r1", "phase_005"]:
        write(ROOT / "reports" / phase / "PARTITION_VALIDATION.json", validation)
    lock = {
        "governance_confirmed": True,
        "partition_valid": True,
        "paths": {
            p.relative_to(ROOT).as_posix(): sha256_file(p)
            for p in [
                out / "partition.local.json",
                out / "selected_takes.local.json",
                out / "governance.json",
                ROOT / "configs/phase_005.json",
            ]
        },
    }
    write(out / "scope_lock.json", lock)
    decision = ROOT / "docs/decisions/PHASE_004_R1_005_AUTHORIZATION.md"
    decision.write_text(
        "# Phase 004-R1 and bounded Phase 005 authorization\n\n"
        "Provenance: CONFIRMED_BY_PROJECT_LEADER. The explicit reply `1` maps to the first affirmative option of the scope question. It confirms applicable consent, institutional conditions and internal software use for all 201 recordings, internal PCAP reconstruction, simulated losses, derived processing and HAR training/evaluation. This is an attestation, not an invented ethics approval, consent certificate, licence or redistribution grant. Previous author permissions remain confirmed.\n\n"
        "Current execution: maximum twelve deterministic training takes, clean and independent 10%/25% losses, limited technical smoke training only. Adopt acquisition-block embargo partition 72/31/33/32/33 after integrity checks. Final-test captures, derivatives and outcomes remain sealed. No full-scale training or Phase 006. Calibration remains unused until later authorized selection is complete.\n",
        encoding="utf-8",
    )
    agents = ROOT / "AGENTS.md"
    original = agents.read_text(encoding="utf-8")
    agents.write_text(
        "# Active Phase 004-R1 / bounded Phase 005 update\n\n"
        "The latest explicit scientific instructions supersede earlier no-training limits only for a maximum twelve-take training-only technical pilot. Expanded consent, institutional and internal software scope is CONFIRMED_BY_PROJECT_LEADER (literal option 1); see docs/decisions/PHASE_004_R1_005_AUTHORIZATION.md. Do not request it again. Adopt the existing acquisition-block embargo candidate after checks. Test observations remain sealed. Only clean and independent 10%/25% smoke conditions, no full-scale training or Phase 006. Preserve all historical reports and artifacts.\n\n"
        + original,
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"locked": True, "selected": [r["take"] for r in selected], "counts": dict(counts)}
        )
    )


if __name__ == "__main__":
    main()
