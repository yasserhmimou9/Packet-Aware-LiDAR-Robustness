# ruff: noqa: E501 -- frozen scientific protocol prose.
"""Freeze all inference artifacts and the primary amendment before calibration."""

import json
from datetime import UTC, datetime
from pathlib import Path

from lidar_debias.reproducibility import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_008"
report = ROOT / "reports/phase_008"
manifest = []
selection = json.loads((ROOT / "outputs/phase_007/selection.json").read_text())
registry = json.loads((ROOT / "outputs/phase_006/run_registry.json").read_text())
for family in ["P0", "P1", "P5", "GRUD"]:
    for run in selection["selected"][family]["runs"]:
        paths = [
            ROOT / run["folder"] / "best.pt",
            ROOT / f"outputs/phase_006/checkpoints/pointnet_final_s{run['seed']}_lr0.0003/best.pt",
        ]
        manifest.append(
            {
                "model": "strong_GRUD" if family == "GRUD" else family,
                "seed": run["seed"],
                "paths": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths},
            }
        )
for family in ["pointnet", "trust", "grud"]:
    for run in registry:
        if run["family"] == family and run["stage"] == "final":
            p = ROOT / "outputs/phase_006/checkpoints" / run["name"] / "best.pt"
            manifest.append(
                {
                    "model": family,
                    "seed": run["seed"],
                    "paths": {p.relative_to(ROOT).as_posix(): sha256_file(p)},
                }
            )
for p in (ROOT / "outputs/phase_006").rglob("*.pkl"):
    if "random" in str(p) or "rf" in str(p):
        manifest.append(
            {
                "model": "random_forest",
                "seed": p.stem,
                "paths": {p.relative_to(ROOT).as_posix(): sha256_file(p)},
            }
        )
manifest.append({"model": "prior", "seed": 0, "probabilities": [0.25] * 4, "paths": {}})
value = {
    "timestamp_utc": datetime.now(UTC).isoformat(),
    "models": manifest,
    "normalizer_sha256": sha256_file(ROOT / "outputs/phase_006/normalizer.local.json"),
    "partition_sha256": sha256_file(ROOT / "outputs/phase_005/partition.local.json"),
    "config_sha256": sha256_file(ROOT / "configs/phase_008.yaml"),
    "inference": "frozen eval; BF16 neural; physical batch32; PointNet cache clearing",
    "no_recognition_weight_updates": True,
}
target = report / "FROZEN_MODEL_MANIFEST.json"
if not target.exists():
    target.write_text(json.dumps(value, indent=2))
for name, text in {
    "PRIMARY_ENDPOINT_AMENDMENT.md": "# Primary amendment\n\nFrozen before calibration/test access. Primary: equal-take MacroF1(P1,A) minus MacroF1(P1,C),50% burst32 MSOP,H2s. Aggregate five corruption seeds and three model seeds; compute per-seed take-equal MacroF1 then equal average. Clean counted once. Original compact Trust versus compact GRU-D becomes secondary. Positive means random point deletion performs better. B/C is not a pure temporal causal effect. No population guarantee.\n",
    "CALIBRATION_PROTOCOL.md": "# Calibration protocol\n\nFrozen models,33 calibration takes,separate mask domain8080201,clean/independent10%/25%,all eligible H2s,stride1s,prefix3s anchors. Zero-loss reference every take; positive10/25 reference lexicographic first per class. Same B/C packet masks,exact A/B budgets. Temperature scalar per model/seed minimizes equal-condition then equal-take then equal-anchor NLL,boundedT[.05,20]. Labels only in fitting/evaluation,never confidence inputs. Confidence MSP,top-two margin,negative entropy,temperature MSP. Shared deployment thresholds per model/seed/method across unknown conditions. Sort weighted scores descending; include complete tie group reaching target50/70/90%; empty windows always abstain. Report achieved coverage including empty denominator. Fixed15 equal-width ECE bins,Brier=sum class squared errors. Calibration-fit only,no independent deployment claim. Risk-coverage uses complete tied groups,not oracle label ordering; AURC integrates from0 through attainable maximum via right-step risk. PartialAURC uses shared[0,min attainable coverage] for compared methods,reported unnormalized.\n",
    "FINAL_BENCHMARK_PROTOCOL.md": "# Locked final benchmark preparation\n\nDo not execute in Phase008.32 test takes remain sealed. Models per frozen manifest; three training seeds retained,prior once. Clean unique; A/B/C x independent/burst32 x10/25/50 x seeds8090101..8090105. stable_seed(domain,take) builds paired B/C masks. A/B exact retained point counts before observation processing. Frozen PointNet sampling policy1024points; H2000ms,stride1000,prefix3000,causal delivery+packet clipping. Thresholds fixed on seven calibration conditions,no burst or50% fitting. Report realized packet/point retention,scan membership,clipping,availability; no pure temporal B/C claim. Per condition compute take-equal MacroF1 per training/corruption seed then equal-average; paired contrasts A-B,B-C,clean-corruption. Retain all anchors and forced empty prior for recognition; selective empty abstention. Descriptive recording/block and seed variation; overlapping windows/variants/seeds are not independent participants. Planned figures: primary paired A-C effects,condition/model rankings,realized retention,per-class recalls,risk-coverage and coverage/risk by condition. No inference of equivalence from small difference,no population significance or conformal guarantee.\n",
}.items():
    p = report / name
    if not p.exists():
        p.write_text(text + "\nFrozen UTC: " + value["timestamp_utc"] + "\n")
(report / "FINAL_BENCHMARK_CONFIG_HASH.txt").write_text(value["config_sha256"] + "\n")
print("Frozen models:", len(manifest))

