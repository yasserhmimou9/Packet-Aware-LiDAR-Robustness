"""Finalize the permitted blocked Phase 003A preparation,without participant replay."""

import ctypes
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import UTC, datetime
from pathlib import Path

from lidar_debias.decoder_validation.review_package import (
    build_bundle,
    load_baseline,
    verify_history,
)
from lidar_debias.reproducibility import code_version, config_hash, load_config, sha256_file

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase_003a"
OUTPUT = ROOT / "outputs/phase_003a"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def process_resources(process):
    """Windows child CPU and peak working set,read from its still-open process handle."""
    if sys.platform != "win32":
        return {
            "cpu_seconds": None,
            "peak_working_set_bytes": None,
            "measurement_note": "Windows process accounting unavailable",
        }

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    times = kernel.GetProcessTimes
    times.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    times.restype = wintypes.BOOL
    memory = psapi.GetProcessMemoryInfo
    memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    memory.restype = wintypes.BOOL
    created, ended, system, user = (wintypes.FILETIME() for _ in range(4))
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    handle = wintypes.HANDLE(int(process._handle))
    cpu_ok = times(
        handle, ctypes.byref(created), ctypes.byref(ended), ctypes.byref(system), ctypes.byref(user)
    )
    memory_ok = memory(handle, ctypes.byref(counters), counters.cb)

    def ticks(value):
        return (value.dwHighDateTime << 32) + value.dwLowDateTime

    return {
        "cpu_seconds": (ticks(system) + ticks(user)) / 10**7 if cpu_ok else None,
        "peak_working_set_bytes": counters.PeakWorkingSetSize if memory_ok else None,
        "measurement_note": "GetProcessTimes and GetProcessMemoryInfo;child process only",
    }


def run_measured(arguments):
    sidecar = OUTPUT / ("resource_" + arguments[0].replace("/", "_").replace(".", "_") + ".json")
    wrapped = [
        sys.executable,
        "scripts/measure_phase_003a_command.py",
        "--measurement",
        str(sidecar),
        *arguments,
    ]
    start = time.perf_counter()
    process = subprocess.Popen(
        wrapped,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stdout, stderr = process.communicate()
    measured = {
        "command": " ".join(str(a) for a in wrapped),
        "exit_code": process.returncode,
        "wall_seconds": time.perf_counter() - start,
        **json.loads(sidecar.read_text(encoding="utf-8")),
    }
    return measured, stdout, stderr


def original_checkpoint():
    expected = {
        "data/raw/archives/WorkLiDAR-201 Dataset.rar": (
            "2eab58751f37b1db59a8f3e7ab2e7049b4eed49771cb24740471182b9399c0ea"
        ),
        "references/WorkLidar201.pdf": (
            "d1bb57d1da3cb6ed7b5786ab0c47b260abc40a8ade242ae2be3d8f407ad7576f"
        ),
    }
    records = []
    for name, digest in expected.items():
        path = ROOT / name
        actual = sha256_file(path)
        if actual != digest:
            raise ValueError("Original resource changed: " + name)
        records.append({"path": name, "sha256": actual, "bytes": path.stat().st_size})
    return {
        "checked_utc": datetime.now(UTC).isoformat(),
        "records": records,
        "matches_prior_phase_digests": True,
        "scope": "Archive and manuscript byte hashing only;no recording decoded",
    }


def figures(resource):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = REPORT / "figures"
    folder.mkdir(exist_ok=True)
    panels = [
        (
            "frame_counts",
            "Original and reconstructed frames",
            "No recordings selected; no original frames compared.\n"
            "Reconstructed scans: 0 (execution count).\nOriginal frame population: not measured.",
        ),
        (
            "matching_outcomes",
            "Matching outcomes by recording category",
            "Standing / walking / sitting / lying: NOT RUN.\n"
            "No recording categories instantiated from participant metadata.\n"
            "Exact and multiset match rates: undefined.",
        ),
        (
            "coordinate_discrepancies",
            "Coordinate discrepancy distribution",
            "NOT MEASURED\nNo real point pairs or residual samples.\n"
            "An empty histogram would not demonstrate agreement.",
        ),
        (
            "temporal_outcomes",
            "Temporal correspondence outcomes",
            "NOT MEASURED\nNo replay callbacks aligned with original exports.\n"
            "Host, callback and hardware clocks remain distinct.",
        ),
        (
            "boundary_accounting",
            "Scan boundary accounting",
            "NOT MEASURED\nNo real scans classified as interior, incomplete or unknown.\n"
            "Synthetic boundary checks are software tests only.",
        ),
        (
            "provenance_coverage",
            "Packet provenance coverage",
            "NOT MEASURED ON REAL DATA\nNew-point bookkeeping tested synthetically.\n"
            "Original row ownership and physical indexing: unverified.",
        ),
    ]
    for name, title, text in panels:
        fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
        fig.patch.set_facecolor("#f6f8fb")
        ax.set_axis_off()
        ax.set_title(title, fontsize=18, loc="left", pad=24)
        ax.text(0.02, 0.77, "BLOCKED_GOVERNANCE", color="#963f13", fontsize=16, weight="bold")
        ax.text(0.02, 0.43, text, fontsize=12, linespacing=1.8, va="center")
        ax.text(
            0.02,
            0.06,
            "Phase 003A | no synthetic result presented as a participant measurement",
            fontsize=10,
            color="#4d5866",
        )
        fig.savefig(folder / (name + ".png"), dpi=150, metadata={"Software": "LiDAR-Debias"})
        plt.close(fig)
    rows = resource["measured_commands"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    labels = ["Preparation", "All tests", "Ruff lint", "Ruff format"]
    axes[0].barh(labels, [r["wall_seconds"] for r in rows], color="#386b9b")
    axes[0].set_xlabel("Wall time (seconds)")
    axes[0].set_title("Observed child commands")
    memory = [r["peak_working_set_bytes"] for r in rows[:2]]
    if all(value is not None for value in memory):
        axes[1].barh(labels[:2], [v / 2**20 for v in memory], color="#669b8b")
        axes[1].set_xlabel("Peak working set (MiB)")
        axes[1].text(
            0.02,
            0.02,
            "Ruff native processes: not instrumented",
            transform=axes[1].transAxes,
            fontsize=9,
        )
    else:
        axes[1].text(0.1, 0.5, "Memory counter unavailable", transform=axes[1].transAxes)
    axes[1].set_title("Separate process peaks; not additive")
    fig.suptitle("Preparation and software checks only — real pilot NOT EXECUTED", fontsize=14)
    fig.savefig(folder / "resources.png", dpi=150, metadata={"Software": "LiDAR-Debias"})
    plt.close(fig)


def documents(resource, tests):
    measured = resource["measured_commands"]
    wall = sum(row["wall_seconds"] for row in measured)
    peak = max((row["peak_working_set_bytes"] or 0) for row in measured)
    texts = {
        "REPORT.md": f"""# Phase 003A — préparation contrôlée et décision scientifique

Date : 30 novembre 2026, Africa/Casablanca. Résultat scientifique unique : **BLOCKED**.
Le pilote réel porte le statut **BLOCKED_GOVERNANCE** ; aucun décodage participant
n'a été exécuté. La préparation logicielle autorisée est terminée et soumise à revue.

## Motif et autorisation

L'autorisation générale des auteurs est acquise, selon la confirmation du responsable
du projet : **OBTAINED_REPORTED_BY_PROJECT_LEADER**. Elle n'est pas redemandée.
Les documents consultés n'établissent toutefois pas les conditions de consentement
et institutionnelles applicables à ce traitement interne. Cela ne démontre pas une
absence de consentement : les pièces justificatives restent à établir. Le cahier
des charges exige explicitement ces conditions avant tout décodage.

La notice de l'archive logicielle indique qu'aucune licence de distribution n'a encore
été choisie ; le dépôt affiche séparément Apache-2.0. Les modalités applicables à ce
logiciel doivent être clarifiées. Aucune conclusion juridique n'est inventée.
Le décodeur tiers n'a pas été exécuté. Le prototype Python préparé est limité aux
fixtures synthétiques : sa parité numérique avec V8 et le logiciel historique n'est
pas démontrée. Aucun moteur d'exécution réel validé n'est livré comme opérationnel.

## Comptabilité effective

| Dimension | Résultat réel |
|---|---|
| Enregistrements sélectionnés / décodés | 0 / 0 ; sélection différée |
| Trames originales comparées | 0 ; population des prises sélectionnées non mesurée |
| Scans reconstruits / points reconstruits | 0 / 0 |
| Contreparties intérieures évaluables | Non mesurées, dénominateur non établi |
| Correspondances exactes / par multiensemble | Non mesurées |
| Taux conditionnel / couverture globale | Non définis (`null`), jamais 100 % ou 0 % |
| Écarts géométriques / temporels | Non mesurés |
| Frontières incomplètes / inconnues | Non mesurées |
| Provenance des points réels | Non validée ; faisabilité logicielle testée synthétiquement |

Les sept tables locales ont uniquement leurs en-têtes : leur vacuité signifie
`NOT_RUN`, et ne signifie pas zéro erreur. Les sept figures sont reproductibles ;
six indiquent explicitement l'absence de mesure, la dernière présente les ressources
effectivement observées pendant la préparation et les vérifications.

## Ce qui est établi

Le code public déjà obtenu à la phase 002B est épinglé au commit
`4a098f4474320f103f14cdc08a13ac69ea20862f`, archive 1.0.0. Huit fichiers sont
empreintés sans exécution. Leurs détails figurent dans DECODER_SOURCE_MANIFEST.json.
Les déclarations des développeurs sur l'origine historique et leurs résultats
de reproduction restent distinctes des observations du projet. Leur résultat
149/150 n'est ni une mesure de cette phase ni un seuil d'acceptation.

Les composants préparés couvrent la lecture PCAP en flux sans tri, les mises à jour
DIFOP, les propriétés de calibration, la provenance par point, les frontières avant
comparaison, les égalités XYZI exactes et par multiensemble avec multiplicité, les
ambiguïtés de doublons, les appariements monotones et les dénominateurs vides.
Ils n'établissent aucune exactitude physique du capteur. L'écart de temporisation
documentaire 3,15 µs contre 1,73 µs reste ouvert.

## Vérification et ressources

La suite complète comporte **{tests} tests réussis**, dont 55 nouveaux tests
synthétiques de cette phase ; Ruff lint et format passent. TEST_RESULTS.txt conserve
les commandes, codes de sortie et diagnostics. Les premiers défauts de mise en forme
ont été corrigés avant les vérifications finales. Aucune dépendance n'a été installée.

Les quatre commandes mesurées totalisent {wall:.3f} s de temps mural ; le maximum
des pics de mémoire de leurs processus enfants est {peak / 2**20:.2f} MiB.
Ce total ne représente ni la durée entière du travail ni un benchmark de décodage.
RESOURCE_USAGE.json détaille CPU, périmètre, instant des mesures et limites.
La consommation du pilote réel est non mesurée. Les tests historiques peuvent
initialiser CUDA pour vérifier la reproductibilité ; aucun classifieur n'est entraîné.

Les 148 fichiers historiques sont comparés à leurs empreintes initiales. Les quatre
archives antérieures conservent leur intégrité. Le RAR original et le manuscrit
conservent leurs empreintes des phases précédentes, contrôlées avant et après la
finalisation. Aucun PCD, PCAP, fichier d'annotation ou de calibration n'est ouvert
pour traitement dans cette phase.

## Portée scientifique et remise

RQ1 (reproduction des PCD), RQ2 (provenance réelle), RQ3 (frontières/export) restent
non évaluées. RQ4 distingue les règles logicielles inspectées de l'exactitude physique
non vérifiée. Un jeu intérieur vide ou une couverture insuffisante ne peut produire
un succès ; aucune hypothèse n'est déclarée confirmée ou réfutée par l'absence de données.

Le dossier de revue contient uniquement le code du projet, la configuration, les
documents et diagnostics agrégés ; les sorties locales détaillées en sont exclues.
Archive : `artifacts/phase_003a_review.zip`, empreinte détachée et validation voisines.
Il faut documenter les conditions applicables et terminer la validation du moteur
de référence avant toute exécution réelle. Toute reprise doit préserver ce dossier
et utiliser une révision explicitement autorisée. Aucune phase 003B ou 004 n'est commencée.
""",
        "EXECUTIVE_SUMMARY.md": """# Phase 003A executive summary

Primary scientific outcome: **BLOCKED**. Real execution: **BLOCKED_GOVERNANCE**.
Permitted source inspection, local preparation and synthetic software validation are complete.
Author authorization is obtained as reported by the project leader. Applicable consent
and institutional processing conditions remain undocumented in the available evidence.
Software-use conditions are also unresolved. No participant capture or calibration was
opened for decoding, no take was selected, no original frame compared, no scan reconstructed.
Match rates, discrepancy distributions, boundary and provenance coverage are NOT MEASURED.
See REPORT.md (French), RESOURCE_USAGE.json and TEST_RESULTS.txt for measured preparation checks.
The numerical prototype is not reference validated; no operational real-data backend is claimed.
""",
        "GOVERNANCE_CHECKPOINT.md": """# Governance and execution checkpoint

Author authorization: **OBTAINED_REPORTED_BY_PROJECT_LEADER**. Team membership and
intended coauthorship are project-leader reports,not independently invented approvals.
The explicit Phase 003A instruction requires applicable consent and institutional
conditions to be documented before participant decoding. No supporting record or
decision establishing those conditions was identified in the reviewed project documents.
Existing metadata consent flags are not substitutes for those records. This is an
evidence gap,not a finding that consent is absent or the processing is unlawful.

| Prerequisite | Evidence/state |
|---|---|
| General author scientific authorization | Obtained,project-leader confirmation |
| Applicable consent conditions | Not established; no evidence file entered |
| Institutional processing conditions | Not established; no institutional decision invented |
| Software-use conditions | Package LICENSE_NOTICE unresolved against repository license label |
| Pinned and inspected source | Eight member hashes recorded; prior-source matches explicit |
| Dependencies | Inspected package has no npm dependencies; decoder uses Buffer/runtime |
| Local isolation preparation | Restricted workspace,scratch guard,socket denial test |
| Reference execution isolation | Not cleared; socket patch is not OS isolation |
| External participant transmission | None; no reference code execution or participant replay |

No general author permission is requested again. A missing-information question about
applicable conditions was raised; no supporting clarification was received before this
checkpoint. Silence does not satisfy prerequisites. No new network access, installs,
services or third-party execution were needed for this preparation. Disabling unrelated
services/network for a reference process remains an execution prerequisite,not a claim
that all host services were disabled. Do not change boolean gates without recorded evidence.
""",
        "DECODER_PROVENANCE.md": """# Decoder provenance and source inspection

Official source: https://github.com/Soufnex/WorkLiDAR201/tree/4a098f4474320f103f14cdc08a13ac69ea20862f
Commit: `4a098f4474320f103f14cdc08a13ac69ea20862f`. Acquisition archive release 1.0.0,
SHA-256 `0996136bffc56703d5f881441d7039e38357ab8775cbb518190838a497a8c20c`,52,594 bytes,
obtained in Phase 002B and reused locally. Eight exact current member hashes appear in
DECODER_SOURCE_MANIFEST.json,with independently checked prior-phase matches where available.
Package/notice entries absent from the prior member list are newly hashed,not falsely
described as independently matched. No third-party executable is bundled or executed.

The developer provenance reports a headless refactor prepared 2026-11-27 from historical
commit `13323da9ec4176950a5b586f39a052dfbd5ce2db` plus uncommitted recorder/fixes.
LF-normalized historical hashes and derivation notes are developer reports; the complete
historical acquisition tree is not independently available here. Extraction of calibration/
MSOP logic and changes to CLI/HTTP/preview/archive paths preclude an automatic identity claim.
The developer-reported replay result is not independently replicated by this phase.

Observed installed runtime is in RUN_PROVENANCE.json (Node v24.12.0 during preparation).
The package requests Node >=20,dependencies {}; developer-reported v24.22.1 is a separate
observation. No npm install/test/replay command ran. Inspected decoder.js has no require/import;
the network acquisition,tracking and identity paths were not loaded. Existing Python package
versions and lockfile hashes are recorded independently; no environment was created or installed.

## Inspected rules,not physical validation

MSOP payload length 1248,identifier 55aa055a; DIFOP a5ff005a11115555. Twelve blocks begin
at 42+100*b with ffee flag,azimuth BE uint16 in 0.01 degree,32 slots,laser=slot%16.
Distance is BE uint16*0.0025 m,range gate 0.1–180 m. DIFOP corrections start at 468/564,
16 signed 3-byte entries each,0.01 degree units; byte 300==0 selects dual return.
The preparation port rejects sign bytes outside 0/1,where the candidate handles other
nonzero signs more permissively; this intentional strictness is not historical parity.
Calibration revisions and invalid updates are accounted for; no real snapshot was read.

Azimuth differences use the next same-packet block,wrap by 36000,and fallback >100
to dual20/single40; terminal block uses20. Firing uses1.73*i microseconds divided by
dual55.56/single111.12. Coordinates: x=d*cos(v)*cos(h)+0.03498*cos(raw_h),
y=-d*cos(v)*sin(h)-0.03498*sin(raw_h),z=d*sin(v). Horizontal correction is added to
the interpolated angle; coordinates round with Math.round(value*1000)/1000 and
serialize as LE float32 XYZI,intensity from the raw byte. Python/V8 transcendental
and negative-zero behavior are not independently parity tested; source_round normalizes
negative zero. Never infer bytewise reference identity from synthetic Python checks.

Wrap requires previous azimuth >30000,current <6000 and closes the prior scan before
adding the current block. Callback threshold is >=1000 points; every wrap resets the
buffer even below threshold. Initial pre-roll is unknown; EOF tail is not a callback.
Global source frame IDs differ from per-take exported PCD indices. Export sampling uses
timestamp-last >=1000/hz-5 ms,last starts0. PCAP host time is millisecond-granular in
microsecond fields and synthetic wrappers are not original wire headers. Hardware time
bytes are retained as uninterpreted hex in the prototype,not decoded physical point time.

Manufacturer manual 1.0.1 and SDK commit897b14d3bdb6186a75df27ba51b65b5bd5557723 were
inspected in Phase 002B. Manual3.15 microseconds versus decoder1.73 remains unresolved,
along with firmware/calibration identity. Source copying cannot independently validate timing.
""",
        "GEOMETRIC_EQUIVALENCE.md": """# Geometric equivalence

Real-data status: NOT MEASURED. No original/reconstructed pair exists in this run.
Primary comparisons require exact point count,intensity and float32 XYZI bytes in order,
or exact sorted 16-byte XYZI rows preserving all multiplicities when ordering alone differs.
Complete PCD identity and binary-body identity are separate diagnostics. Missing points
are never deleted. Duplicate XYZI rows retain an ownership ambiguity flag,even if the
multiset agrees. A successful geometry comparison does not establish unique temporal alignment.

The 1 mm source rounding and float32 representation are documented numerical mechanisms,
not a fitted tolerance. Row-index maximum XYZ differences are separately labelled diagnostic,
not permutation invariant and not evidence of point correspondence. No physical noise,
distance-resolution allowance,ICP,rigid fitting or class-dependent correction is used.
Synthetic tests establish comparator behavior only. No real coordinate distribution is drawn.
""",
        "TEMPORAL_EQUIVALENCE.md": """# Temporal and export equivalence

Real-data status: NOT MEASURED. No host/PCD/callback timestamps were aligned.
PCAP record order and timestamp ties/reversals are preserved; the parser does not sort.
Hardware bytes,host receipt time and scan callback time have distinct meanings. A global
offset requires recorded evidence; default0 is not a claim that historical clocks coincide.
No per-frame offset fitting or arbitrary timestamp window is implemented. The fixed5 ms
source sampling tolerance is used only in the export rule,not as an alignment tolerance.

The prototype all-optimal maximum-cardinality monotone1:1 assignment solver reports
supported matches and unmatched alternatives without arbitrary tie resolution. Exhausting
the state budget raises an error. It is a software primitive,not a validated real candidate
generator: packet intervals,clock semantics,original timestamps and export metadata must
establish candidate feasibility first. Maximizing count alone does not prove historical
correspondence. Geometric and export-policy acceptance remain separate. Initial last0,
missing pre-roll,callback scheduling and unavailable final tail remain live hypotheses.
""",
        "PACKET_PROVENANCE_VALIDATION.md": """# Packet provenance validation

A. Newly decoded point bookkeeping: synthetic tests retain packet ordinal,block0–11,
slot0–31,slot%16 native index,return group,scan ordinal,calibration revision and host time.
Cardinality and index checks reject malformed ownership. No real-data coverage is measured.
Single-return group2 means unspecified physical echo; dual groups0/1 are source slot groups,
not independently validated physical return identities.

B. Original PCD-row ownership: NOT ESTABLISHED. Exact XYZI duplicates cannot determine
unique packet/channel ownership from geometry alone. Multiset equality retains multiplicity
but does not recover identity. Source order would require a separate demonstrated mapping.

C. Physical channel/laser correctness and timing: UNVERIFIED. Source slot%16 and timing
constants are software interpretation. Manufacturer documentation,firmware and captured
calibration identity need independent corroboration. No point-level timing claim is made.

A provenance-preserving equivalent reconstructed baseline is a technically plausible future
representation,conditional on successful reference/measurement validation. This phase does
not establish its real feasibility or authorize representation replacement or packet loss.
""",
        "BOUNDARY_CASE_ANALYSIS.md": """# Boundary cases

Real scans by boundary status: NOT MEASURED (not zero boundary failures).
The prototype classifies before inspecting geometry: initial pre-roll unknown; interior
supported only after an observed wrap closes a previously wrap-started buffer; malformed
blocks/invalid calibration make the affected buffer unknown; EOF tail incomplete and not
emitted as an eligible callback. A complete-looking interior is not proof of no acquisition
packet loss. Valid callback additionally requires1000 points. Under-threshold segments remain
explicit; the source reset rule is preserved. Unknown/boundary original frames remain in
unconditional accounting in any future run. No first/last scan is dropped because it mismatches.

Synthetic fixtures exercise initial/wrap/interior/tail,invalid block and threshold cases.
Their counts are not transferred to the real-data inventory. Clock/export availability and
calibration initialization remain additional eligibility conditions for any future mapping.
""",
        "MISMATCH_ANALYSIS.md": """# Mismatch analysis

Real-data mismatches: NOT MEASURED. Header-only mismatch_inventory.csv means NOT_RUN,
not an empty successful error audit. There is no observed failure distribution to interpret.
No author-reported replay result is relabelled as this project's result.

Prespecified failure hypotheses include missing pre-roll,unclosed tails,calibration changes,
unknown return mode,block interpolation/terminal-block behavior,source-runtime rounding,
PCD ordering/negative zero,duplicate ownership,frame-ID/index confusion and callback clock
semantics. No hypothesis is confirmed by preparation alone. Malformed input must stop or
be explicitly accounted for; it must not silently disappear from denominator counts.
""",
        "SCIENTIFIC_DECISION.md": """# Scientific decision

Exactly one primary outcome: **BLOCKED**.
Software preparation and synthetic checks: COMPLETE. Real pilot: NOT_EXECUTED,
BLOCKED_GOVERNANCE plus SOFTWARE_USE_CONDITIONS_NOT_ESTABLISHED and a reference backend
that is not cleared/validated. No success threshold is tuned to author-reported149/150.

RQ1 historical PCD reproduction: NOT TESTED. RQ2 real packet ownership: NOT TESTED.
RQ3 boundary/export correspondence: NOT TESTED. RQ4 software/physical distinction:
source rules inspected; historical parity and physical sensor accuracy UNVERIFIED.
No hypothesis passes through a vacuous empty set. Synthetic comparator failures are
capable of rejecting proposed mappings,but they are not scientific participant results.

If eventually executed,coverage must include the four classes and every selected take
with positive interior support. Every evaluable interior counterpart must satisfy the
prespecified exact/multiset criteria and unique alignment for a correspondence pass.
Failures and boundary/unknown frames remain visible in unconditional coverage. Source
or physical mapping gaps cannot be resolved by good geometry alone. Expansion and
Phase003B/004 require a new explicit scientific decision. None is authorized here.
""",
        "LIMITATIONS.md": """# Limitations

No participant replay,selection,original-frame inventory or real-data metrics were produced.
The guarded runner only prepares blocked outputs; it does not implement an operational
reference execution workflow even if governance flags become true. It fails closed on that
case. The Python numerical port is a synthetic preparation prototype,not a verified replica.
Strict DIFOP sign rejection and negative-zero normalization are known deviations.
The monotone solver requires a scientifically justified candidate generator,not supplied
as a real-data workflow. No end-to-end reference parity test is claimed.

Existing restricted local workspace and scratch/no-overwrite/socket guards prepare isolation;
socket monkeypatching is not an OS sandbox for arbitrary third-party code. Real execution
needs a reviewed process with least privilege and feasible network/service isolation.
Historical full acquisition sources include uncommitted components unavailable here.
No consent/institutional record or software-use clarification was fabricated.

Physical sensor timing,calibration/channel identity,point-level ownership and export-clock
semantics remain unverified. Even a later bounded pass cannot support cross-person,
cross-room or full-dataset claims. Existing dataset limitations remain unchanged.
Resource data cover measured child commands only,exclude editing/tool time and are not
decoder throughput. Peak working set is not allocated-memory accounting and process peaks
cannot be added. GPU utilization and disk I/O were not instrumented. No training occurred.
""",
        "HANDOFF.md": """# Phase 003A handoff

Read REPORT.md,ACCEPTANCE.json,GOVERNANCE_CHECKPOINT.md and RUN_PROVENANCE.json first.
Scientific outcome BLOCKED; no participant findings are available for downstream use.
The general author authorization is already obtained. Establish applicable consent and
institutional internal-processing conditions with evidence; clarify software-use conditions.
Record any exact historical sources/working-tree hashes furnished by collaborating authors.
Do not send questions or files to collaborators without explicit messaging authorization.

The current runner is preparation-only. A reviewed reference backend,synthetic parity tests,
evidence-linked gates and a concrete isolated execution setup are still needed before real
replay. Merely flipping YAML flags does not enable participant decoding. Do not reuse this
completed directory or archive: preserve them and obtain an explicit revision scope if resuming.
Then apply the deterministic Phase002B rule from audited Phase001 metadata,hash the private
selection and inputs before replay,and never replace failures. Keep at most6 original takes,
one at a time,with all callbacks and selected original frames accounted for locally.

Review ZIP excludes outputs/,data/,reference binaries,third-party sources,environments,
credentials and detailed participant tables. The detached digest and validation JSON are
beside the ZIP. Verify CRC,all internal manifest entries and detached SHA-256 on receipt.
No permanent processed dataset,corruption,training,split freeze or Phase003B/004 is authorized.
""",
        "FIGURE_README.md": """# Aggregate figures

Reproduce only in an authorized unfinished revision using finalize_phase_003a.py.
frame_counts,matching_outcomes,coordinate_discrepancies,temporal_outcomes,
boundary_accounting and provenance_coverage explicitly display missing real measurements.
They have no fabricated bars,zero-error distributions or synthetic-as-real percentages.
resources.png uses measured preparation/test/static-check child-process wall time and
Windows peak working set from RESOURCE_USAGE.json. No participant geometry is plotted.
""",
    }
    for name, text in texts.items():
        (REPORT / name).write_text(text, encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    target = ROOT / "artifacts/phase_003a_review.zip"
    if target.exists() or (REPORT / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed phase;use an authorized revision")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    baseline = load_baseline(ROOT)
    before = verify_history(ROOT, baseline)
    original_before = original_checkpoint()
    write_json(REPORT / "ORIGINAL_RESOURCE_CHECKPOINT.json", original_before)
    commands = [
        ["scripts/run_phase_003a.py"],
        ["pytest", "-q"],
        ["ruff", "check", "src", "scripts", "tests"],
        ["ruff", "format", "--check", "src", "scripts", "tests"],
    ]
    measurements, logs = [], []
    for arguments in commands:
        measured, stdout, stderr = run_measured(arguments)
        measurements.append(measured)
        logs.append(
            "COMMAND: "
            + measured["command"]
            + "\n"
            + stdout
            + stderr
            + "\nEXIT_CODE: "
            + str(measured["exit_code"])
        )
        (REPORT / "TEST_RESULTS.txt").write_text("\n\n".join(logs) + "\n", encoding="utf-8")
        if measured["exit_code"]:
            raise RuntimeError("Preparation/check failed;see TEST_RESULTS.txt")
    match = re.search(r"(\d+) passed", logs[1])
    if not match:
        raise ValueError("Test count missing")
    test_count = int(match.group(1))
    resource = {
        "scope": "Measured preparation and software-check child commands only",
        "measurement_started_utc": started,
        "measured_commands": measurements,
        "real_pilot": json.loads(
            (OUTPUT / "computational_resource_summary.json").read_text(encoding="utf-8")
        ),
        "gpu_utilization": None,
        "gpu_measurement_note": (
            "Not instrumented;historical reproducibility tests may initialize CUDA;no training"
        ),
        "disk_bytes_snapshot": sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file()),
        "disk_scope": "Local phase outputs before figure generation/packaging;not disk I/O",
        "all_phase_wall_time": None,
        "limitations": "Excludes editing/tool time and parent process;not decoder throughput",
    }
    write_json(REPORT / "RESOURCE_USAGE.json", resource)
    figures(resource)
    documents(resource, test_count)
    after = verify_history(ROOT, baseline)
    original_after = original_checkpoint()
    write_json(
        REPORT / "PRESERVATION_RESULT.json",
        {
            "before": before,
            "after": after,
            "original_before": original_before,
            "original_after": original_after,
            "historical_archives": json.loads(
                (REPORT / "HISTORICAL_INTEGRITY.json").read_text(encoding="utf-8")
            ),
            "recording_assets": "Not opened for decoding;no original writes performed",
        },
    )
    config = load_config(ROOT / "configs/phase_003a.yaml")
    version_names = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "torch",
        "matplotlib",
        "PyYAML",
        "pytest",
        "ruff",
    ]
    node = subprocess.run(["node", "--version"], capture_output=True, text=True, check=False)
    provenance = {
        "phase": "003a",
        "date": "2026-11-30",
        "timezone": "Africa/Casablanca",
        "finalized_utc": datetime.now(UTC).isoformat(),
        "code": code_version(ROOT),
        "config_sha256": config_hash(config),
        "inputs_sha256": {
            name: sha256_file(ROOT / name)
            for name in [
                "configs/phase_003a.yaml",
                "docs/decisions/PHASE_003A_AUTHORIZATION.md",
                "docs/decisions/DATASET_AUTHORIZATION.md",
                "reports/phase_002b/SOURCE_PROVENANCE.json",
                "reports/phase_003a/PRESERVATION_BASELINE.json",
            ]
        },
        "seed": config["seed"],
        "config": config,
        "environment": {
            "python": sys.version,
            "platform": platform.system(),
            "node_version": node.stdout.strip(),
            "node_check_exit": node.returncode,
            "dependencies": {name: importlib.metadata.version(name) for name in version_names},
            "installations_performed": False,
        },
        "checks": measurements,
        "tests_passed": test_count,
        "new_synthetic_tests": 55,
        "author_authorization": "OBTAINED_REPORTED_BY_PROJECT_LEADER",
        "scientific_outcome": "BLOCKED",
        "real_pilot_executed": False,
        "reference_code_executed": False,
        "participant_data_transmitted": False,
        "new_network_requests": False,
        "models_trained": False,
        "corruptions_generated": False,
        "partitions_frozen": False,
        "phase_003b_or_004_started": False,
        "development_checks": [
            {
                "command": "python -m pytest tests/test_decoder_validation.py -q",
                "exit_code": 0,
                "result": "41 passed in0.28s before additional tests",
            },
            {
                "command": "python -m ruff check --fix [new phase files]",
                "exit_code": 1,
                "result": "64 authoring errors;1 fixed,63 remaining;output truncated",
            },
            {
                "command": "python -m ruff format [new phase files]",
                "exit_code": 0,
                "result": "12 files reformatted,1 unchanged",
            },
            {
                "command": "python -m ruff check [new phase files]",
                "exit_code": 1,
                "result": "3 E501 line lengths;subsequently corrected",
            },
            {
                "command": "python -m pytest tests/test_decoder_validation.py -q",
                "exit_code": 0,
                "result": "55 passed in0.34s",
            },
            {
                "command": "python -m ruff check --fix scripts/finalize_phase_003a.py",
                "exit_code": 1,
                "result": "6 authoring findings;E731 and E501;no automatic fixes",
            },
            {
                "command": "python -m ruff format [new phase files including finalizer]",
                "exit_code": 0,
                "result": "1 reformatted,13 unchanged",
            },
            {
                "command": "python -m ruff check [new phase files including finalizer]",
                "exit_code": 1,
                "result": "8 E731/E501 findings;subsequently corrected",
            },
            {
                "command": "python -m ruff format [finalizer and runner]",
                "exit_code": 0,
                "result": "1 reformatted,1 unchanged",
            },
            {
                "command": "python -m ruff check src scripts tests",
                "exit_code": 0,
                "result": "All checks passed before finalization",
            },
        ],
        "measurement_scope": "Source inspection and first-party synthetic preparation only",
    }
    write_json(REPORT / "RUN_PROVENANCE.json", provenance)
    (REPORT / "TEST_RESULTS.txt").write_text(
        "\n\n".join(logs)
        + "\n\nAUTHORING CHECK HISTORY:\n"
        + json.dumps(provenance["development_checks"], indent=2)
        + "\n\nSynthetic fixtures validate software only;no real/reference decoder results.\n",
        encoding="utf-8",
    )
    criteria = [
        ("Author authorization recorded", "SATISFIED", "GOVERNANCE_CHECKPOINT.md"),
        ("Applicable consent/institutional conditions", "BLOCKED", "GOVERNANCE_CHECKPOINT.md"),
        ("Applicable software-use conditions", "BLOCKED", "DECODER_PROVENANCE.md"),
        ("Pinned source inspection/hashes", "SATISFIED", "DECODER_SOURCE_MANIFEST.json"),
        ("Operational reference backend/parity/isolation", "NOT_ESTABLISHED", "LIMITATIONS.md"),
        ("Real deterministic selection and input hashes", "NOT_RUN", "PILOT_SELECTION.json"),
        ("Real geometry equivalence", "NOT_MEASURED", "GEOMETRIC_EQUIVALENCE.md"),
        ("Real temporal/export correspondence", "NOT_MEASURED", "TEMPORAL_EQUIVALENCE.md"),
        ("Real packet/row ownership", "NOT_MEASURED", "PACKET_PROVENANCE_VALIDATION.md"),
        ("Real scan boundary accounting", "NOT_MEASURED", "BOUNDARY_CASE_ANALYSIS.md"),
        ("Synthetic and existing tests/Ruff", "SATISFIED", "TEST_RESULTS.txt"),
        ("Historical resources preserved", "SATISFIED", "PRESERVATION_RESULT.json"),
        ("Restricted scope and aggregate-only packaging", "SATISFIED", "RUN_PROVENANCE.json"),
    ]
    acceptance = {
        "phase": "003a",
        "status": "PREPARATION_COMPLETE_REAL_DATA_BLOCKED",
        "scientific_outcome": "BLOCKED",
        "software_preparation_status": "COMPLETE",
        "real_pilot_status": "BLOCKED_GOVERNANCE",
        "real_pilot_complete": False,
        "historical_correspondence_pass": False,
        "tests_passed": test_count,
        "criteria": [
            {"id": f"AC{i + 1:02d}", "criterion": title, "status": state, "evidence": evidence}
            for i, (title, state, evidence) in enumerate(criteria)
        ],
        "archive_validation_evidence": "artifacts/phase_003a_review.zip.validation.json",
        "archive_verification_sequence": "Verify pending and final ZIP CRC/manifest;"
        "verify detached SHA;preserve history;failure prevents successful completion",
        "next_phase_authorized": False,
    }
    write_json(REPORT / "ACCEPTANCE.json", acceptance)
    artifact = build_bundle(ROOT, target)
    artifact.update(verify_history(ROOT, baseline))
    artifact["separate_report_matches_archived_report"] = True
    # REPORT has no profile paths;verify its exact public bytes rather than assume identity.
    import zipfile

    with zipfile.ZipFile(target) as archive:
        if archive.read("reports/phase_003a/REPORT.md") != (REPORT / "REPORT.md").read_bytes():
            raise ValueError("Separately supplied report differs from archive")
    write_json(target.with_suffix(".zip.validation.json"), artifact)
    print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()
