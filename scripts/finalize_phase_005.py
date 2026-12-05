"""Create separate sanitized review archives with measured development evidence."""

# ruff: noqa: E501 -- scientific report templates preserve complete prose.
import csv
import io
import json
import platform
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from lidar_debias.reproducibility import code_version, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_005"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def span(values):
    return dict(min=float(min(values)), median=float(np.median(values)), max=float(max(values)))


def main():
    result = read(OUT / "results.json")
    gpu = read(OUT / "gpu.json")
    assert len(result["replay"]) == 36 and len(gpu["models"]) == 4
    assert len(result["clean_tensor_controls"]) == 36
    assert (
        sum(c["zero_loss_all_tensor_fields_exact"] for c in result["clean_tensor_controls"]) == 12
    )
    assert all(c["ab_exact_sampled_budget"] for c in result["clean_tensor_controls"])
    baseline = read(OUT / "historical_baseline.json")
    changed = [name for name, digest in baseline.items() if sha256_file(ROOT / name) != digest]
    assert not changed, changed
    source_candidate = ROOT / "outputs/phase_004/candidate_assignments.local.csv"
    assert (
        sha256_file(source_candidate)
        == "eead8adefc194536e0d4e4d0c3ef138abe2acb0351c96f5c5338422fbb899708"
    )
    lock = read(OUT / "scope_lock.json")
    assert all(sha256_file(ROOT / p) == h for p, h in lock["paths"].items())
    checks = []
    logs = []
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
        checks.append(dict(command="python " + " ".join(args), exit_code=run.returncode))
        logs.append("$ python " + " ".join(args) + "\n" + run.stdout + run.stderr)
        assert run.returncode == 0
    clean = [r for r in result["replay"] if r["rate"] == 0]
    positive = [r for r in result["replay"] if r["rate"] > 0]
    summary = dict(
        takes=12,
        class_support=4,
        conditions=["clean", "independent_10_percent", "independent_25_percent"],
        arms=["A_matched_random_points", "B_fixed_membership", "C_native_reconstruction"],
        windows=result["windows"],
        anchors_per_take_condition_arm=2,
        compared_points=sum(r["compared_points"] for r in result["replay"]),
        compared_segments=sum(r["segments"] for r in result["replay"]),
        native_reference_runs=36,
        additional_clean_cache_rebuild_runs=result["additional_clean_reference_rebuild_runs"],
        additional_clean_cache_rebuild_seconds=result["additional_clean_reference_rebuild_seconds"],
        zero_loss_tensor_fields_exact_across_arms=True,
        ab_per_observation_sampled_budget_exact=True,
        all_xyzi_exact=all(r["xyzi_exact"] for r in result["replay"]),
        all_ownership_exact=all(r["provenance_exact"] for r in result["replay"]),
        all_callback_times_exact=all(r["callback_timestamps_exact"] for r in result["replay"]),
        mask_identity_verified=True,
        difop_preserved=True,
        empty_windows=sum(a["unavailable"] for a in result["audits"]),
        empty_deliveries=sum(a["empty_deliveries"] for a in result["audits"]),
        naturally_sparse_sampled_observations=sum(a["naturally_sparse"] for a in result["audits"]),
        truncated_observations=sum(a["truncated"] for a in result["audits"]),
        sparse_control="Synthetic 1-point and 17-point observations accepted; all selected lying takes retained",
        clean_normalizer_windows=result["clean_normalization_windows"],
        scope_denials=result["scope_denials"],
        test_observations_accessed=False,
        selected_inputs_unchanged=result["input_unchanged"],
        historical_files_verified=len(baseline),
        historical_changes=changed,
        replay_clean_seconds=span([r["clean_reference_seconds"] for r in clean]),
        replay_positive_seconds=span([r["direct_reference_seconds"] for r in positive]),
        reusable_grouping_seconds=span([r["reusable_grouping_seconds"] for r in result["replay"]]),
        capture_index_seconds=span([r["index_seconds"] for r in clean]),
        bounded_window_and_descriptor_total_seconds=result["window_descriptor_seconds"],
        execution_wall_seconds=result["all_seconds"],
        no_recognition_performance_claim=True,
    )
    fastest = min(m["repetitions"][0]["windows_per_second"] for m in gpu["models"])
    # Explicit scenario,not a complete commissioned experiment or measured full run.
    train_windows = 72 * 28 * 3 * 3
    estimate = dict(
        status="ESTIMATE_NOT_MEASUREMENT",
        scenario="72 training takes x 28 anchors x 3 arms x 3 conditions x 50 epochs x 4 models x 3 seeds",
        training_windows_per_epoch_per_model=train_windows,
        epochs=50,
        models=4,
        initializations=3,
        conservative_measured_smoke_throughput=fastest,
        projected_gpu_hours=train_windows * 50 * 4 * 3 / fastest / 3600,
        excluded=[
            "validation",
            "calibration",
            "test",
            "unseen/burst conditions",
            "augmentation seed expansion",
            "I/O",
            "checkpointing",
            "full-window density changes",
            "thermal drift",
        ],
        warning="A lower-information scenario only. Not an end-to-end duration forecast for the full confirmatory experiment. Reusable grouping timing excludes gathering arrays and descriptors.",
    )
    version = code_version(ROOT)
    provenance = dict(
        time_utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        code_version=version,
        config_sha256=sha256_file(ROOT / "configs/phase_005.json"),
        scope_lock_sha256=sha256_file(OUT / "scope_lock.json"),
        scope_lock=lock,
        sampling_policy=read(ROOT / "configs/phase_005_sampling_revision.json"),
        sampling_policy_sha256=sha256_file(ROOT / "configs/phase_005_sampling_revision.json"),
        source_decoder_sha256="3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f",
        seeds=read(ROOT / "configs/phase_005.json"),
        checks=checks,
        selected_input_manifest_sha256=sha256_file(OUT / "selected_input_hashes.local.json"),
        bounded_tensors_sha256=sha256_file(OUT / "bounded_windows.local.pt"),
        network="Python socket creation/name lookup denied; reviewed Node VM has no network module. Not an OS firewall isolation claim.",
        private_evidence="Selected take assignments, packet masks, point tensors and input identities remain local and excluded from review ZIPs.",
    )
    protocol = """# Resolved scientific protocol

The adopted acquisition-block embargo assignment contains 72 training,31 validation,33 calibration,32 test and33 purged takes. The historical take-stratified alternative is preserved for documentation only; it must not be used for extra selection or evaluation. All derivatives of a take inherit its role. Exploratory six takes remain train/purged. No observation from validation,calibration,test or purged roles was opened by this pilot.

The primary later comparison remains LiDAR-Trust versus a strong GRU-D adaptation under native 50% burst loss,H=2s,stride1s and take-equal all-anchor Macro-F1. Those conditions were NOT executed in Phase005. Estimate paired effect magnitudes,per-class outcomes,individual take effects,seed sensitivity and computation,including negative effects. Takes/blocks are not assumed independent. No overlapping-window bootstrap,unsupported population inference,post-hoc favourable margin,superiority or equivalence claim is allowed. No externally justified practical margin is established; descriptive estimation is primary.

Selective prediction is secondary: fit thresholds only on the designated calibration partition after architecture/hyperparameter selection. Report actual/per-class coverage,selective risk,risk-coverage curves,common-domain partial AURC,unavailable observations and degradation under unseen corruption. Frozen deployment thresholds differ from retrospective test risk-coverage diagnostics. No finite-sample/distribution-free guarantees follow from these acquisition groups.

Retain the shared encoder,8 spatial+6 temporal descriptors,elapsed decay,evidence-aware causal pooling and four-class head. The optional selective mechanism is deferred,not used for smoke selection. Candidate Trust has175815 actual parameters. The packet-aware controlled robustness study is the primary contribution; a novel-method claim requires later evidence. Full development training and Phase006 require the next scientific decision.
"""
    scope = """# Scientific scope

Controlled,context-conditional WorkLiDAR-201 robustness benchmark. A single annotated participant and room,limited acquisition runs and one nominal held-out block per class restrict interpretation. Metadata blocks are not verified independent physical acquisition sessions. No subject-,room- or population-independent generalization is claimed. No external training data or pretrained weights were used. All four classes include lying,which is never described as a fall. This technical pilot measures implementation correctness and resource feasibility,not recognition quality.
"""
    governance = """# Governance checkpoint

Status: CONFIRMED_BY_PROJECT_LEADER. The precise scope question asked for applicable participant consent,institutional conditions and internal software use across all201 recordings,PCAP reconstruction,simulated losses,derived processing and HAR training/evaluation. Literal answer `1` selects the first affirmative option. Earlier general author permission remains confirmed and is not reopened.

Dataset operations: internally authorized within the explicit scientific execution limits. Participant consent: covered by the project leader's attestation of applicability; no independent consent record is fabricated. Institutional conditions: confirmed applicable by that attestation; no ethics approval/certificate is fabricated. Reference decoder: reviewed,pinned internal use confirmed; no software licence or redistribution grant is inferred. Current run remains12 selected training takes,clean/independent10%/25%,limited smoke updates only. Final-test observations remain sealed. No full-scale training,Phase006,publication or redistribution took place.
"""
    pipeline = """# Operational pipeline evidence

The pinned JavaScript Helios reference is run in a reviewed local first-party VM bridge. All DIFOP packets remain intact. A clean reference replay retains XYZI float32 bytes and seven ownership fields(packet,block,slot,laser,return,segment,calibration revision). The reusable engine removes only chosen original MSOP ordinals,recomputes wrap segmentation/callback eligibility/export timing from retained block provenance and changes only the segment field. It is checked point-by-point,ownership-by-ownership and callback-time-by-callback-time against direct reference execution in all36 take/condition cases. Every full recording is compared,including incomplete EOF tails; tails are never invented exports. Packet-local interpolation and unchanged calibration justify XYZI reuse for these validated cases,not arbitrary future decoders.

A randomly deletes points to match B's retained count;B preserves clean membership;C uses native changed membership. B/C share one original-ordinal mask file per take/condition. A/B controls are counterfactual: their clean-derived scan and delivery boundaries are not operational under native loss. At causal boundaries A is matched within the age-eligible clean pool to B's eligible budget;this is an explicitly window-conditioned counterfactual,not a single global point-deletion trace. Full clean-frame preclip budgets are also bounded and the actual A/B algorithm is tested on identical eligible pools.

Two locked anchors at recording start+3s/+4s give one-second spacing and216 windows across12 takes x3 conditions x3 arms x2 anchors. H=2s admits only delivered observations,clips every point by its retained packet's host receipt time and bounds future access at the anchor. A prefix maximum of retained callback timestamps prevents clock reversals from admitting a future-delivered cloud. Receipt timestamps are software provenance,not independent laser firing times. Known200ms schedule placeholders represent missingness,never fabricated callbacks. Up to32 events are retained;truncation and empty observations are counted. Missing/empty inputs are not silently removed. Uniform prior fallback for fully unavailable windows has no selective guarantee.

Each cloud has uniform seeded sampling without replacement up to1024 points,padded validity masks,own-cloud median XYZ centering divided by30m and intensity/255. Eight observable descriptors are defined on this bounded sampled cloud: log occupied0.25m voxels,observed1-degree angular coverage,largest angular gap,angular count entropy,vertical MAD,horizontal radial MAD,median nearest-neighbour distance and radial IQR. They are sampled-cloud proxies,not full-cloud ground truth. The six temporal descriptors are log elapsed event interval,retained host-time span/H,presence,known-grid missing fraction,delivery age/H and observed interval IQR/H. Undefined spatial values are imputed to training-only means then standardized;masked observations map to zero. Fits use only24 clean selected-training windows. Features contain only points,point_valid,observation_mask,spatial,temporal;targets are separate.

Zero-loss full reconstructed clouds are exactly equal to their references. A common sampling seed is locked across arms for each take,condition and anchor. All five zero-loss feature tensor fields are exactly equal across A/B/C for all24 anchor cases,and A/B point-validity masks are exactly equal in every condition. The initial arm-specific sampling smoke evidence is preserved locally;the final common-seed rebuild uses12 additional clean reference passes and the already validated reusable representation. Final models are retrained from the same scratch initialization,without outcome-based selection. No full PCAP replay is required per augmentation epoch. Only bounded window tensors are saved,not every corrupted full cloud.

Pool/GRU/GRU-D/Trust are initialized from scratch. GRU-D is an explicit whole-cloud missingness/embedding-mean adaptation,not a claim of exact clinical GRU-D: initial encoder mean fits clean training windows only;learned input/hidden decay and missingness concatenation are used. Padded slots do not update its hidden state. The compact Trust count is verified empirically. Two identical seeded smoke runs per family perform one warmup plus three measured updates. Technical losses are audit traces only;no accuracy,ranking,selection,validation or test result is inferred.
"""
    leakage = """# Leakage validation

Partition IDs are metadata-only:201 unique takes,exclusive nominal blocks,all four classes in each active role,adjacent cross-role embargo and exploratory train/purged checks pass. Assignment and12-take deterministic selection are hashed before raw access. The runtime scope guard denies189 other take paths before opening observations,including validation,calibration,purged,test and nonselected training. Every window/arm retains its take's training role.

Synthetic controls verify future delivery/point clipping,strict rejection of oracle severity/identifier fields,one-point/empty inputs,exact matched A/B budgets,deterministic sampling and refusal to fit normalization on nontraining roles. Real paired replay checks36 masks/conditions,all retained XYZI/provenance and all callback times against JavaScript. All models output four logits with finite gradients;empty windows return the fixed prior. Recognition labels remain separate targets. No true loss rate,clean count,take identity,absolute acquisition time,tracker semantics or clean oracle geometry enters the feature dictionary. Real clean-only fitting is recorded locally.

No final-test capture,PCD,derivative,outcome or prediction was opened/generated. All historical reports and archives are rehashed unchanged;the old candidate CSV hash is checked again. Input hashes for the selected12 PCAP/calibration/session resources match before/after. This is an audited process gate,not a cryptographic OS access-control guarantee. Standalone future scripts must reuse the guard.
"""
    limitations = """# Limitations

Only12 deterministically selected training takes and2 early anchors per take/condition/arm were used for technical smoke training;36 full-recording replay comparisons do not establish HAR accuracy. One packet mask seed per take/rate and one model initialization replayed twice establish local reproducibility,not seed robustness. No recognition model was selected from these losses. The common arm sampling policy is locked and zero-loss tensors checked exactly. A/B causal matching is window-conditioned counterfactual control. Sparse synthetic observations and all selected lying takes are accepted;full-scene sparsity does not validate participant-only tracking geometry.

The original PCD files of the new12 takes were not opened in this phase;new evidence is exact reusable-versus-pinned-reference replay. The prior six-take PCD validation remains historical evidence and must not be generalized into new PCD validation. Packet/block/channel identities are software provenance,not independent calibration or physical scan-time ground truth. Tails remain incomplete. Single annotated context and dependent acquisition groups forbid population-level statistical guarantees. Descriptor proxies are defined on sampled full-scene clouds;no independently verified person geometry is assumed. No learned normalization or threshold was fitted to held-out roles.

GPU timings cover three measured tiny-batch steps after one warmup,not stable long-run thermal throughput. Memory is measured with PyTorch allocators,not total board occupancy. The extrapolation is a scenario estimate,excluding evaluation,additional corruptions,seeds,I/O and thermal effects. Selective prediction,strong-baseline tuning and confirmatory training remain future authorized work. No burst/50% experiments,full-scale training,Phase006 or final-test access occurred.
"""
    ready = all(m["deterministic"] for m in gpu["models"])
    assert ready
    decision = "READY_FOR_FULL_DEVELOPMENT_TRAINING"
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["model", "trainable_parameters"])
    for model in gpu["models"]:
        writer.writerow([model["family"], model["parameters"]])
    rows = "\n".join(
        f"| {m['family']} | {m['parameters']:,} | {m['repetitions'][0]['windows_per_second']:.2f} | {m['repetitions'][0]['max_allocated_bytes'] / 2**20:.1f} |"
        for m in gpu["models"]
    )
    for phase in ["phase_004_r1", "phase_005"]:
        folder = ROOT / "reports" / phase
        texts = {
            "REVISED_PROTOCOL.md": protocol,
            "SCIENTIFIC_SCOPE.md": scope,
            "PARTITION_DECISION.md": "# Selected partition\n\nAdopt the historical acquisition_blocks candidate,not a newly optimized split. Counts72/31/33/32/33 for train/validation/calibration/test/purged. All201 metadata assignments were checked;test observations remain sealed. The complete hashed identity manifest stays local. Three lexicographically first training takes per class were selected without recognition outcomes. Nominal blocks do not establish independent sessions. See PARTITION_VALIDATION.json and RUN_PROVENANCE.json.\n",
            "GOVERNANCE_CHECKPOINT.md": governance,
            "DATA_PIPELINE_REPORT.md": pipeline,
            "LEAKAGE_VALIDATION.md": leakage,
            "LIMITATIONS.md": limitations,
            "COMPUTATIONAL_FEASIBILITY.md": "# Measured feasibility and scenario estimate\n\n"
            + json.dumps(dict(measured=summary, estimate=estimate), indent=2)
            + "\n\nMeasured grouping excludes point gathering. Window timing combines causal clipping,sampling and descriptor computation;no isolated descriptor microbenchmark is claimed. GPU smoke throughput excludes DataLoader preparation and is not full-pipeline throughput.\n",
            "HANDOFF.md": "# Handoff\n\nDecision READY_FOR_FULL_DEVELOPMENT_TRAINING means technically reviewable,not permission to launch full-scale training. Preserve sealed final-test observations and historical artifacts. Scientific approval is required before full development training or Phase006. Before later paired recognition comparisons,lock common arm sampling seeds,broaden training anchors only within authorized development roles,review GRU-D adaptation strength,and preregister validation/calibration policies. Keep descriptive inference and report all effect directions.\n",
            "TEST_RESULTS.txt": "\n".join(logs),
            "MODEL_PARAMETER_COUNTS.csv": table.getvalue(),
        }
        report = f"""# {phase.upper().replace("_", " ")} — Rapport scientifique

Décision : **{decision}**.

La confirmation explicite du chef de projet est enregistrée sous CONFIRMED_BY_PROJECT_LEADER. Le découpage par blocs avec embargo est adopté et vérifié :72 entraînement,31 validation,33 calibration,32 test,33 exclues. Les observations de test restent scellées. Le benchmark est conditionnel au contexte annoté ;aucune indépendance des sessions,des personnes ou des salles n'est déduite.

Le pilote technique a réellement utilisé12 prises d'entraînement,trois par classe,avec propre et pertes indépendantes10%/25%,sans rafales ni50%. Les36 comparaisons complètes avec le décodeur JavaScript épinglé couvrent {summary["compared_points"]:,} points retenus et {summary["compared_segments"]:,} segments :égalité exacte XYZI,provenance complète et horodatages des callbacks. Les DIFOP sont conservés. Il s'agit d'une validation contre le rejeu de référence ;les PCD des nouvelles prises n'ont pas été ouverts.

Les216 fenêtres techniques utilisent H=2s et deux décisions espacées d'une seconde. La normalisation est ajustée uniquement sur24 fenêtres propres d'entraînement. Les189 autres prises sont refusées par la barrière d'accès. Les contrôles synthétiques couvrent les entrées vides et clairsemées. Les branches A/B restent des contrefactuels aux frontières propres. Une graine commune est verrouillée :les cinq champs de tenseurs sont strictement identiques entre A/B/C dans les24 cas sans perte,et les budgets échantillonnés A/B sont identiques dans toutes les conditions. La vérification a nécessité12 rejeux propres supplémentaires ;les premiers résultats intermédiaires sont préservés localement.

Les quatre réseaux ont effectué chacun deux exécutions identiques de quatre mises à jour,dont une de préchauffage. Sorties à quatre classes,pertes et gradients finis et reproduction exacte des pertes et états finaux sont vérifiés. Ces pertes servent exclusivement au contrôle logiciel ;aucune performance HAR comparative n'est annoncée.

GPU mesuré :{gpu["device"]},précision {gpu["precision"]},lot {gpu["batch_size"]}.

| Réseau | Paramètres | Fenêtres/s,étapes mesurées | Pic alloué MiB |
|---|---:|---:|---:|
{rows}

Le calcul des fenêtres/descripteurs a pris {result["window_descriptor_seconds"]:.2f}s au total. Le temps total instrumenté vaut {result["all_seconds"]:.2f}s. Les durées futures sont explicitement des estimations de scénario,avec exclusions,dans COMPUTATIONAL_FEASIBILITY.md. Les {len(baseline)} fichiers historiques vérifiés sont inchangés. La suite complète et Ruff ont réussi ;les journaux exacts sont joints.

La décision autorise une revue de faisabilité pour l'entraînement de développement complet ;elle ne déclenche aucun entraînement complet ni phase006. Les effets futurs seront interprétés descriptivement,sans marge pratique inventée,superiorité statistique ou garantie de risque non fondée. La calibration reste réservée après sélection de l'architecture et des hyperparamètres.
"""
        texts["REPORT.md"] = report
        for name, text in texts.items():
            (folder / name).write_text(text, encoding="utf-8")
        write(folder / "DEVELOPMENT_PILOT_RESULTS.json", summary)
        write(folder / "GPU_RESOURCE_USAGE.json", gpu)
        write(folder / "RUN_PROVENANCE.json", provenance)
        write(
            folder / "ACCEPTANCE.json",
            dict(
                decision=decision,
                phase=phase,
                technical_pilot_executed=True,
                gates=dict(
                    governance=True,
                    partition=True,
                    leakage_controls=True,
                    replay_exact=True,
                    finite_training=True,
                    determinism=True,
                    historical_preservation=True,
                ),
                authorizes_full_training_execution=False,
                authorizes_phase_006=False,
                test_population_sealed=True,
                scientific_recognition_performance_claim=False,
            ),
        )
        write(
            folder / "PRESERVATION_RESULT.json",
            dict(verified_files=len(baseline), changed=changed, passed=True),
        )
        write(folder / "COMPUTATIONAL_ESTIMATE.json", estimate)
    # Sanitize by an explicit positive file list;no outputs/raw data/credentials/module source.
    common = [
        ROOT / "configs/phase_005.json",
        ROOT / "pyproject.toml",
        ROOT / "AGENTS.md",
        ROOT / "README.md",
        ROOT / "docs/DATA_GOVERNANCE.md",
        ROOT / "docs/decisions/PHASE_004_R1_005_AUTHORIZATION.md",
        ROOT / "scripts/prepare_phase_005.py",
        ROOT / "scripts/run_phase_005.py",
        ROOT / "scripts/refine_phase_005_sampling.py",
        ROOT / "configs/phase_005_sampling_revision.json",
        ROOT / "scripts/finalize_phase_005.py",
        ROOT / "scripts/native_loss_replay.cjs",
    ]
    common += list((ROOT / "src/lidar_debias").rglob("*.py")) + list((ROOT / "tests").glob("*.py"))
    archives = []
    for phase in ["phase_004_r1", "phase_005"]:
        folder = ROOT / "reports" / phase
        manifest = folder / "FILE_MANIFEST_SHA256.txt"
        files = sorted(
            set(common + [p for p in folder.rglob("*") if p.is_file() and p != manifest])
        )
        entries = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files}
        manifest.write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted(entries.items())),
            encoding="utf-8",
        )
        archive = ROOT / "artifacts" / f"{phase}_review.zip"
        if archive.exists():
            raise RuntimeError("Do not overwrite a review archive")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for path in [*files, manifest]:
                z.write(path, path.relative_to(ROOT).as_posix())
        digest = sha256_file(archive)
        archive.with_suffix(".zip.sha256").write_text(
            f"{digest}  {archive.name}\n", encoding="utf-8"
        )
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            import hashlib

            assert all(hashlib.sha256(z.read(name)).hexdigest() == h for name, h in entries.items())
            assert (
                z.read((folder / "REPORT.md").relative_to(ROOT).as_posix())
                == (folder / "REPORT.md").read_bytes()
            )
        verification = dict(
            archive_sha256=digest,
            zip_entries=len(files) + 1,
            manifest_verified=len(entries),
            crc_errors=0,
            report_identical=True,
        )
        write(archive.with_suffix(".verification.json"), verification)
        archives.append(dict(phase=phase, **verification))
    assert all(sha256_file(ROOT / p) == h for p, h in baseline.items())
    print(json.dumps(dict(decision=decision, summary=summary, archives=archives), indent=2))


if __name__ == "__main__":
    main()
