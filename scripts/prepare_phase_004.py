"""Prepare a provisional confirmatory protocol from audited metadata,without training."""
# ruff: noqa: E501 -- scientific Markdown templates retain equations and tables.

import csv
import importlib.metadata
import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from lidar_debias.decoder_validation.review_package import verify_history
from lidar_debias.literature.package import make_manifest, sanitize
from lidar_debias.protocol.design import (
    CLASSES,
    ROLES,
    candidate_partitions,
    compact_parameter_count,
    decision_count,
    groups,
    validate_partition,
)
from lidar_debias.reproducibility import code_version, config_hash, load_config, sha256_file

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase_004"
OUT = ROOT / "outputs/phase_004"
MANIFEST = "reports/phase_004/FILE_MANIFEST_SHA256.txt"
REQUIRED = "REPORT.md ACCEPTANCE.json EXECUTIVE_SUMMARY.md GOVERNANCE_SCOPE.md RESEARCH_QUESTIONS.md HYPOTHESES.md PARTITION_FEASIBILITY.md PARTITION_PROTOCOL.md CANDIDATE_PARTITION_SUMMARY.csv LEAKAGE_PREVENTION.md INFERENCE_CONTRACT.md TEMPORAL_PROTOCOL.md METHOD_SPECIFICATION.md MATHEMATICAL_FORMULATION.md BASELINE_SPECIFICATION.md BENCHMARK_PROTOCOL.md METRIC_DEFINITIONS.md STATISTICAL_ANALYSIS_PLAN.md ABLATION_PLAN.md COMPUTATIONAL_FEASIBILITY.md NOVELTY_CHECKPOINT.md THREATS_TO_VALIDITY.md TEST_RESULTS.txt RUN_PROVENANCE.json FILE_MANIFEST_SHA256.txt HANDOFF.md".split()


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def allowed(name):
    parts = name.split("/")
    if any(p in {"", ".", "..", "__pycache__"} for p in parts) or "\\" in name or ":" in name:
        return False
    if name in {
        "AGENTS.md",
        "pyproject.toml",
        "uv.lock",
        "configs/phase_004.yaml",
        "docs/decisions/PHASE_004_AUTHORIZATION.md",
    }:
        return True
    if parts[0] in {"src", "scripts", "tests"} and Path(name).suffix == ".py":
        return True
    if name in {"scripts/reference_decoder_bridge.cjs", "scripts/native_loss_replay.cjs"}:
        return True
    return (
        len(parts) == 3
        and parts[:2] == ["reports", "phase_004"]
        and parts[2]
        in set(
            REQUIRED
            + [
                "PRESERVATION_BASELINE.json",
                "PRESERVATION_RESULT.json",
                "METADATA_FEASIBILITY.json",
                "PARAMETER_COUNTS.json",
                "CATALOGUE_REUSE.csv",
                "READING_LEDGER.json",
            ]
        )
    )


def package(target):
    candidates = [
        ROOT / n
        for n in [
            "AGENTS.md",
            "pyproject.toml",
            "uv.lock",
            "configs/phase_004.yaml",
            "docs/decisions/PHASE_004_AUTHORIZATION.md",
        ]
    ]
    for folder in ["src", "scripts", "tests", "reports/phase_004"]:
        candidates.extend((ROOT / folder).rglob("*"))
    payload = {
        p.relative_to(ROOT).as_posix(): p.read_bytes()
        for p in sorted(set(candidates))
        if p.is_file()
        and not p.is_symlink()
        and allowed(p.relative_to(ROOT).as_posix())
        and p.relative_to(ROOT).as_posix() != MANIFEST
    }
    (ROOT / MANIFEST).write_bytes(make_manifest(payload))
    public = {n: sanitize(b) for n, b in payload.items()}
    public[MANIFEST] = make_manifest(public)
    if target.exists():
        raise FileExistsError("Preserve completed artifact")
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(public.items()):
            archive.writestr(name, data)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert archive.read(MANIFEST) == make_manifest(
            {n: archive.read(n) for n in names if n != MANIFEST}
        )
        assert all(allowed(n) for n in names)
        assert archive.read("reports/phase_004/REPORT.md") == (REPORT / "REPORT.md").read_bytes()
    digest = sha256_file(target)
    target.with_suffix(".zip.sha256").write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    assert target.with_suffix(".zip.sha256").read_text(encoding="utf-8").split()[0] == sha256_file(
        target
    )
    result = {
        "files": len(public),
        "manifest_entries": len(public) - 1,
        "crc_ok": True,
        "manifest_ok": True,
        "sha256": digest,
        "detached_sha256_ok": True,
        "separate_report_matches": True,
        "strict_allowlist_ok": True,
        "detailed_assignments_excluded": True,
    }
    write_json(target.with_suffix(".zip.validation.json"), result)
    return result


def documents(summary, stats, params, counts):
    role_table = "| Candidate | Role | Takes | Standing | Walking | Sitting | Lying | Nominal blocks |\n|---|---|---:|---:|---:|---:|---:|---:|\n"
    for strategy in ["take_stratified", "acquisition_blocks"]:
        for role in [*ROLES, "purged"]:
            rows = [x for x in summary if x["strategy"] == strategy and x["role"] == role]
            role_table += (
                f"| {strategy} | {role} | {sum(x['takes'] for x in rows)} | "
                + " | ".join(
                    str(next(x["takes"] for x in rows if x["activity"] == a)) for a in CLASSES
                )
                + f" | {sum(x['nominal_blocks'] for x in rows)} |\n"
            )
    # Blocks are class-pure,so sums across classes count distinct nominal groups.
    report = f"""# Phase 004 — protocole HAR confirmatoire provisoire

Statut unique : **REVISION_REQUIRED**. Le protocole,les contrats d'inférence et les
deux manifestes candidats sont produits ; aucun découpage final n'est approuvé ou figé.
Aucun classifieur n'a été entraîné et aucune nouvelle corruption de captures participantes
n'a été générée. Les tests logiciels antérieurs restent des validations synthétiques.

## Fondements et constat de faisabilité

Les résultats approuvés de003B restent inchangés :180 conditions sur six prises,six
contrôles sans perte,46080 comparaisons A/B à budgets exacts et929857574 comparaisons
de points retenus sans changement XYZI ni provenance manquante.92 conditions fusionnent
des scans,94 réduisent les callbacks et176 changent les exports ; aucune scission.
À50% de pertes en rafales,les rapports médians de callbacks et d'exports sont0,516 et
0,686. L'effet géométrique médian nul des rafales10%,les884 observations fixes vides
et les833 références de ROI indisponibles sur1536 intervalles restent dans l'interprétation.
Ces mesures de scène complète ne démontrent ni visibilité corporelle ni précision HAR.

L'inventaire audité contient201 prises :50 standing,50 walking,50 sitting et51 lying.
Une seule identité annotée,une seule salle et une seule étiquette de session sont présentes.
Cette étiquette ne prouve pas l'indépendance des acquisitions. Le premier jour ne contient
que sept prises standing ; un holdout temporel à quatre classes par date est donc inadéquat.
Les activités forment neuf runs contigus en tenant compte de la date. Les divisions en
blocs de dix prises sont des proxys proposés,et non des acquisitions indépendantes vérifiées.

{role_table}

Les six prises exploratoires sont réservées au développement ou exclues par embargo,
jamais affectées à validation,calibration ou test. Le candidat par prises conserve40
prises de test et32 de calibration,mais partage des blocs d'acquisition entre rôles.
Le candidat par blocs avec embargo d'une prise de chaque côté conserve32 prises de test,
33 de calibration et31 de validation. Chaque rôle tenu à l'écart ne contient que quatre
blocs nominaux,un par classe. La séparation par runs maximaux complets ne permet pas
trois rôles tenus à l'écart avec quatre classes ; notamment les deux runs sitting sont
touchés par l'exploration. Aucun holdout spatial à quatre classes n'est réintroduit.

## Proposition expérimentale concrète

Tâche primaire : reconnaissance causale de la scène complète,sans tracker,à horizons
de2s et décisions toutes les1s après un préfixe proprement défini de3s ;1s/3s et dix
observations fixes sont secondaires. Les ancrages sont indépendants des corruptions.
Les points trop anciens d'un scan fusionné sont exclus selon leurs propres temps hôte
observés ; aucun scan fusionné n'est assimilé à une mesure instantanée propre.

La proposition LiDAR-Trust utilise un encodeur partagé de points,des proxys spatiaux
observables,les masques et intervalles temporels,une agrégation causale et une tête de
classification. Le calcul analytique donne{sum(params.values())} paramètres pour la
variante compacte spécifiée,sans réseau entraîné ni allocation CUDA. Les proxys ne sont
pas des mesures de perte physique et un faible nombre de points ne signifie pas faible
fiabilité : les observations lying naturellement clairsemées doivent rester évaluées.

La comparaison confirmatoire primaire proposée est LiDAR-Trust contre l'adaptation
GRU-D sur le bras C,rafales50%,horizon2s,Macro-F1 forcée à poids égaux par prise.
Les deux systèmes reçoivent les mêmes observations disponibles. L'apprentissage et le
choix d'hyperparamètres futurs utilisent seulement le propre et les pertes indépendantes
10/25% ; les rafales et50% restent des tests de mécanisme/sévérité non utilisés au choix
des modèles. Les graines d'entraînement,validation,calibration et test sont distinctes.
Le Random Forest,PointNet canonique,pooling,GRU,GRU-D,attention qualité et les comparateurs
de sélection par confiance/marge,température et SelectiveNet sont tous spécifiés.

Une fenêtre sans observation conserve sa décision dans tous les dénominateurs : la
classification forcée retourne le prior appris sur train,avec un indicateur indisponible ;
la prédiction sélective s'abstient. Les couvertures0,5/0,7/0,9 sont des points de comparaison
annoncés,non des garanties sous décalage. Une couverture inaccessible reste explicitement
inaccessible. Les seuils de déploiement sont fixés sur calibration,les courbes de rang
sur test restant des diagnostics rétrospectifs distincts de ces seuils opérationnels.

## Révisions nécessaires avant une confirmation scientifique

1. Choisir et approuver la portée de la confirmation : benchmark conditionnel au contexte
   observé,ou prétention à de nouveaux blocs indépendants que ces métadonnées ne justifient pas.
2. Résoudre la faiblesse de calibration et d'incertitude au niveau des blocs. Avec quatre
   groupes indépendants hypothétiques,un test exact apparié bilatéral possède une granularité
   minimale de2/16=0,125. Un bootstrap de milliers de fenêtres ne corrige pas cette limite.
3. Fixer une marge d'amélioration pratiquement pertinente avant tout accès aux résultats
   du test final. Aucune marge Macro-F1 ne peut être justifiée par les seuls effets géométriques
   de003B ; elle reste non établie,plutôt qu'inventée après observation.
4. Avant toute opération étendue,confirmer la couverture des201 prises pour reconstruction,
   corruptions et entraînement. Les confirmations antérieures restent acquises ; leur portée
   explicite sur six prises n'est pas automatiquement étendue. Cette condition ne bloque pas
   la préparation de protocole ni l'analyse de métadonnées autorisées ici.

La contribution principale défendable à ce stade est une étude contrôlée de mesure et
d'évaluation,avec un benchmark interne reproductible. Ni l'architecture provisoire ni
l'assemblage de mécanismes connus n'établissent une nouveauté méthodologique. Un résultat
négatif face aux baselines fortes reste publiable scientifiquement sous réserve des droits
et autorisations de diffusion futurs ; aucune publication n'est autorisée maintenant.

## Vérification et remise

Les tests de fuite,causalité,features interdites,comptage des paramètres et dénominateurs
sélectifs sont exécutés avec toute la suite antérieure ; les résultats effectifs figurent
dans TEST_RESULTS.txt. Les affectations détaillées restent dans outputs/phase_004 et sont
exclues de l'archive. Les seules synthèses publiques portent sur les effectifs par classe,
rôle et type de groupe. Tous les rapports et archives antérieurs sont conservés.
Arrêt après004 ; aucune autorisation de005,de modèle entraîné ou de partition finale.
La suite complète compte{counts} tests réussis ; Ruff lint et format passent.
"""
    docs = {
        "REPORT.md": report,
        "EXECUTIVE_SUMMARY.md": """# Executive summary

REVISION_REQUIRED. Protocol preparation and metadata analysis are complete;training and
expanded corruptions are not executed. Two exact provisional manifests cover201 takes.
Take grouping gives train105/validation24/calibration32/test40. Nominal acquisition-block
grouping with bilateral one-take boundary purge gives72/31/33/32 plus33 purged takes.
All four classes occur in each retained role. Six exploratory takes are development-only.
Strict maximal-run grouping cannot support all four classes in each held-out role.

The block-aware held-out roles contain only four nominal groups apiece. Their independence
is not established,calibration precision is weak,and a practical Macro-F1 margin remains
unjustified. Resolve the claim scope and these issues before approving/fixing a test.
The candidate model is a175815-parameter compact causal encoder/GRU/evidence-pooling design,
not demonstrated novelty. A measurement/evaluation contribution survives method failure.
""",
        "GOVERNANCE_SCOPE.md": """# Governance scope

Author,participant-consent,institutional and internal reference-use conditions remain
CONFIRMED_BY_PROJECT_LEADER for the documented six-take work. Do not reopen that permission.
Phase004 explicitly permits protocol/statistical design and audited-metadata feasibility
over the inventory. It does not authorize201-take decoding,expanded corruption or training.
Those three operation scopes must be confirmed before a future execution authorization;
no missing signed form or invented certificate is demanded. Internal analysis differs
from release of data,derivatives,models and third-party source. No external redistribution
permission or software licence is inferred. No new raw captures were opened for decoding.
""",
        "RESEARCH_QUESTIONS.md": """# Testable research questions

|RQ|null / alternative|Primary contrast and metric|Unit / confounds|Falsifier|
|---|---|---|---|---|
|1|Packet-masked and count-matched random-point tests yield no recognition gap / a gap|A-B Macro-F1 change at H2,paired per take|Take;point budget,ROI visibility,scene and class|Gap vanishes under exact budgets/duration or context-only controls;random testing predicts held-out packet effects adequately|
|2|Native replay adds no recognition change beyond fixed membership / it does|B-C Macro-F1 and unavailable decisions with identical masks|Take;span,callbacks,exports and acquisition clock|No residual difference under delivered-duration/availability accounting;report equivalence only with justified margin|
|3|Full aggregation does not improve over strong GRU-D adaptation / improves|Full-GRU-D Macro-F1 on native50% bursts,H2;single primary confirmatory contrast|Take or justified larger block;capacity,augmentation,selection and background|No positive robust paired difference;gain disappears in capacity-matched or time-only controls|
|4|Selection has no lower error at comparable coverage / lower error without class-specific sparse-activity rejection|Selective risk at0.7 coverage secondary;0.5/0.9 sensitivity|Take;score calibration,availability,lying sparsity|Coverage unattainable,class coverage collapses,or gain comes solely from rejecting lying/unavailable cases|

No transition/onset detection,physical beam calibration or classification results are claimed.
""",
        "HYPOTHESES.md": """# Hypotheses and estimands

Primary H0:Delta Macro-F1(full minus GRU-D adaptation)<=0;H1:Delta>0 on native50% burst,H2.
This is a proposed directional superiority question,not an approved population claim.
A practical-effect margin is NOT_ESTABLISHED and must be approved before future final-test
access. The zero superiority null does not itself define practical benefit.

Secondary loss gaps:Delta_AB=F1_B-F1_A and Delta_BC=F1_C-F1_B;report signs,paired intervals
and empty/unavailable coverage. Do not infer equivalence from a nonsignificant result.
RQ4 uses risk(full)-risk(calibrated strongest confidence reference) at common achievable
coverage,with per-class coverage. No activity labels enter thresholds at inference.
Retained-point invariance from003B is a software fact on observed pairs,not a HAR hypothesis
already proven. Any failed neural mechanism leaves the controlled measurement study intact.
""",
        "PARTITION_FEASIBILITY.md": f"""# Exact metadata feasibility

{role_table}

Class totals:standing50,walking50,sitting50,lying51. Date1 contains only7 standing;
date2 has43 standing,50 walking,50 sitting,51 lying. One annotated participant/room/session
label;the latter is not an independence certificate. Nine maximal date/activity runs.
Only two sitting runs exist and both contain exploratory takes. Under strict run-level
development containment,no sitting run remains eligible for any held-out role. Therefore
strict maximal-run four-class train/validation/calibration/test partitioning is infeasible.

Nominal blocks are fixed ten-take chunks within each run;they do not prove decorrelation.
The blocked candidate has four groups in each held-out role,one per class. Test32 and
calibration33 takes do not become32/33 independent blocks. One-take boundary purge removes
immediate adjacency but not within-run collection-state dependence. Take-random strategy
shares many nominal blocks across roles. Both are conditional candidates,not adequate
unqualified independent confirmatory partitions. No spatial/date four-class holdout.
""",
        "PARTITION_PROTOCOL.md": """# Provisional partition protocol

Audited inventory only,no classifier outcomes. Canonical seed20261130. Strategy1:
within each class,exclude the six pilot takes from held-out allocation,sort by SHA256
of seed:take and allocate test10,calibration8,validation6;remaining plus pilots train.
Strategy2:sort by audited acquisition order;new run at a date/activity change;split each
run into consecutive chunks of10. Exclude pilot-containing and shorter-than8 chunks
from held-out eligibility. Hash-sort eligible chunk names per class;first test,second
calibration,third validation;others train. Purge both takes adjacent to every cross-role
same-day boundary,using the original assignment before any purge. Blocks may contain
purged and one retained role,but never two retained roles. Pilots may be train or purged.

Private manifests give exact take assignments,run/block tags and durations. Public summary
gives role/class/group support and metadata-estimated anchor opportunities. Both carry
PROVISIONAL_NOT_APPROVED_NOT_FROZEN. Hashes identify review candidates only,not test approval.
Only scientific supervision can choose/modify a scientifically adequate final strategy.
Every derived window/frame/packet mask/model seed inherits the parent take assignment.
""",
        "LEAKAGE_PREVENTION.md": """# Leakage prevention

No take or derivative crosses roles. Exploratory six never enter validation,calibration
or confirmatory test. Validate class support,unique take IDs and block containment;
for blocked design,retain boundary-purge provenance. Audit all actual decision/window
parent IDs before future loading. Overlapping windows remain inside their take.

Train-only statistics:normalization,feature imputation,RF preprocessing,class prior and
augmentation fitting. Validation-only architecture/early-stop/hyperparameter selection.
Calibration-only temperature and deployment selection thresholds. Final test labels never
change model,points,thresholds,corruption schedule or practical margin. No learned
preprocessing can see calibration/test except dedicated specified score calibration.
Data loaders fail closed for activity,IDs,order,absolute time,tracker semantics,clean
counterpart geometry/count and true corruption severity. Metadata diagnostics are a
separate experiment family whose outputs never feed the recognizer.
""",
        "INFERENCE_CONTRACT.md": """# Primary inference contract

Track-free full-scene observation stream. All methods access only delivered observations
at/before the decision anchor. Allowed tensors:available centered XYZI,point-validity
mask,observed spatial proxies,relative host intervals,observed contributing-packet span,
elapsed time and missing-observation masks. No activity/person/take/frame/order/date IDs,
absolute timestamps,tracker predictions,true loss rate,clean point count or clean geometry.

Center XYZ by the current available cloud's median,divide by fixed30m;intensity/255.
No clean centroid or test-fitted scale. Deterministic without-replacement sampling to1024;
pad with invalid-point masks if sparse,never duplicate points to manufacture evidence.
Compute evidence proxies before sampling from available observations only. Own point
count is observable but is not automatically reliability;primary gate excludes raw count.
Occupied-bin count may still encode count/activity,so require quality-only and count-only
diagnostics plus count-matched controls. Preserve naturally sparse lying inputs.

Secondary track-assisted analysis requires an actual causal operational localizer whose
inputs/cost/failures are declared. Clean ROI references may be evaluation-only oracles,
never silently copied to arbitrary corrupted native exports as an autonomous tracker.
Missing localization remains in denominators. No training is performed in004.
""",
        "TEMPORAL_PROTOCOL.md": """# Causal observations and decision time

Primary H2 seconds;secondary H1/H3. Fixed-K10 recent exported observations is a separate
window family. At a same anchor compare it both with its actual duration reported and
with a matched H2 age cap. Primary exported delivery uses the unchanged5Hz source rule;
all-callback input is secondary and shared by all models if studied.

Anchors=session start+3s+k*1s,through recorded end,determined before corruption. Duration
metadata yields potential anchors only,not measured availability. No onset/transition task.
Each model/window resets state at the take/window boundary;no hidden history beyond its
declared horizon. Keep at most32 observed exports,oldest-first truncation if exceeded,
with cap-hit counts. Missing slots are padding plus mask,not future observations.

Distinguish retained packet host span [first,last],callback availability,export selection
and decision anchor. Packet/host time is not physical per-point sensor time. Use a causal
prefix-max availability clock from received observations if host clocks reverse;retain
raw values and log adjustments. This is an explicit derived operational clock,not a
change to decoder scan policy or correction of physical time. Deleted packets cannot
provide inference timestamps. Relative intervals only enter models.

Admit a cloud only if delivered by anchor;primary horizon additionally clips its points
using their own available retained host timestamps to[anchor-H,anchor]. Report older-point
clipping fractions,accumulated span and empty-after-clipping cases. Whole-merged-cloud
plus span descriptor is secondary. All baselines share the selected scope. Entirely
empty windows produce forced train-prior predictions and operational abstention;keep
every anchor in evaluation. Never interpolate future measurements or invent absent times.
""",
        "METHOD_SPECIFICATION.md": """# Candidate LiDAR-Trust specification

Provisional compact shared point MLP4->64->128->256 with ReLU,masked max over points,
projection256->128. This is PointNet-inspired without transform nets,not canonical PointNet.
Then time embedding6->128,128-hidden causal GRU with learned nonnegative elapsed-time
decay,scalar spatial/time evidence gate14->32->1,and causal pooling of states. Four-way
classification. Optional selection head is secondary;the primary comparison is forced.

Spatial d in R8:log occupied centered0.25m voxels,occupied1-degree angular-bin fraction,
largest unsupported angular fraction,normalized angular-count entropy,vertical MAD,
horizontal radial MAD,median observed NN continuity,and range IQR. Available observations
only. They are proxies,not true missing-beam/loss measurements. Raw point count is not
the primary reliability score. Empty/degenerate descriptors carry explicit validity masks.
Training-only feature standardization;constant features safely zero-centered. Undefined
components are imputed by their training-only location statistic and then standardized
to neutral zero. Descriptor validity masks control that computation and are logged,
not concatenated as extra gate channels:the compact gate input remains exactly14.
Entirely empty clouds are excluded by M,not treated as reliable zero descriptors.

Let n be observed point count,theta_b counts in360 one-degree projected-azimuth bins,
p_b=theta_b/n. Angular coverage=#{b:theta_b>0}/360;unsupported fraction=longest circular
run of empty bins/360;entropy=-sum p_b log(p_b)/log360,with0log0=0.
Voxel descriptor=log1p(number of occupied0.25m centered-XYZ cells). Vertical MAD is
median|z-median(z)|;horizontal MAD uses radius in the XY plane. Continuity is median
nearest-other-point distance (duplicates retained),undefined for n<2. Range IQR is
Q75(norm XYZ)-Q25(norm XYZ) using only available points. These definitions are proxies,
not physical beam maps or truth about missing data.

Temporal v in R6:log1p time since previous delivery,observed span/H,presence mask,
observed missing-slot fraction,age of last delivery/H,and observed interval IQR/H.
Missing-slot proxy uses the declared delivery grid,not true dropped packets or clean counts.
Quality gating can encode activity or room context;ablations/descriptor-only baselines
must investigate that risk. No fixed density-to-confidence rule or sparse-lying rejection.
Optional selection receives only model embedding/prediction and observed evidence.
""",
        "MATHEMATICAL_FORMULATION.md": f"""# Mathematical candidate

X: B x T x N x4;Pvalid:B x T x N;M:B x T;N<=1024,T<=32. Shared encoder
e_t=W_p max_(i:Pvalid=1) phi(X_ti) in R128. Empty clouds have M_t=0,no max over an empty
set. Missing encodings are masked padding,not physical zero-coordinate observations.

u_t=e_t+W_v v_t+b_v. Decay gamma_t=exp(-softplus(w_delta)*Delta_t) elementwise R128.
z_t=GRU(u_t,gamma_t*z_(t-1));skip measurement update for missing slots while advancing
elapsed time. q_t=w_q^T ReLU(W_q[d_t;v_t]+b_q)+b'_q. For available t<=anchor,
a_t=softmax_t(w_a^T z_t+b_a+q_t-softplus(lambda)*(anchor-t_avail)).
r=sum_t a_t z_t;p=softmax(W_c r+b_c). No available t:fixed train-prior vector,
unavailable flag true,selection0. No hidden state crosses takes or window starts.

Shapes:W_point=(4,64),(64,128),(128,256);W_p=256x128;W_v=6x128;
W_q=14x32;w_q=32;w_a=128;W_c=128x4. Biases included. No batch-normalization or
transform networks in this compact count. Component parameter counts:
{json.dumps(params, sort_keys=True)}. Total={sum(params.values())},computed arithmetically.
Optional selection head128->32->1 adds4161 parameters and is outside the forced model.

Compute O(B*T*N*(4*64+64*128+128*256)+B*T*128^2),plus descriptor computation.
Occupied bins cost O(n log n),exact NN descriptors O(n log n) per available cloud;
fixed deterministic available-point subsampling for descriptor NN may be required after
resource validation and must then be fixed before final testing. Failure modes:uniform
gates,quality/activity shortcuts,background dominance,stale merged evidence,all-missing
windows,scale-sensitive proxies and improved loss through rejection of a sparse class.
This is an executable mathematical design,not a trained or original architecture claim.
""",
        "BASELINE_SPECIFICATION.md": """# Minimum fair baseline suite

|Baseline|Implementation contract|Fairness controls|
|---|---|---|
|Majority/prior|Train-only class counts;fixed deterministic argmax and probability vector|All anchors and unavailable observations retained|
|RF geometry|Available centered-cloud extents,moments,occupancy and intensity summaries;causal mean/max over same window;500 trees,max_features sqrt;depth/leaf tuned on validation|Train-only scaling/imputation,no IDs/context labels;no hidden oracle ROI|
|PointNet mean/max|Shared compact encoder;masked mean and max pooling separately|Same point sampler,horizon and optimizer budget|
|PointNet causal GRU|Shared encoder,128-hidden GRU,proper missing/padding masks|No future frames or hidden state beyond window|
|GRU-D adaptation|Embedding-level missing mask,time intervals,learned input/hidden decay,train-mean/last-observed imputation|Whole-cloud missingness is not the original per-variable clinical setting;document all departures and preserve causal input/hidden decays|
|Quality-aware aggregation|NAN-style learned feature aggregation and a descriptor-conditioned gate using same observable d/v|No true severity/clean-geometry quality labels;causal mask;not a claimed reproduction of face-recognition scores|
|Confidence selection|max softmax and logit-margin thresholds over best validation-selected classifier|Same calibration role and coverage accounting;strong baseline not only entropy|
|Temperature confidence|Scalar T>0 fit by NLL on dedicated calibration,then confidence/margin thresholds|No test label or held-out-severity fitting|
|SelectiveNet-style|Shared encoder/classifier plus selection and auxiliary classification;selective loss with coverage penalty and auxiliary CE|Same training support and target coverages;no unsupported risk guarantee|

Also include canonical PointNet with input/feature transforms as a larger strong encoder
reference,trained from scratch. Its full architecture/parameter count must be validated
against the primary PointNet specification before future training;do not label the compact
no-TNet model a canonical reproduction. Primary mechanism contrasts share the compact
encoder;larger-baseline results must be reported even if they invalidate method superiority.

Neural families:AdamW lr candidates[1e-4,3e-4,1e-3],weight decay[0,1e-4],dropout[0,.2],
maximum100 epochs,patience10 on seen-regime validation Macro-F1,three initialization seeds,
maximum30 equally budgeted tuning trials per family. No external pretraining. Resource
failure cannot quietly drop a strong baseline;revise the design with explicit accounting.
GRU-D uses established missingness/interval ideas [R033](https://arxiv.org/pdf/1606.01865);
attention aggregation is established [R040](https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Neural_Aggregation_Network_CVPR_2017_paper.html).
Integrated selection is established [R044](https://proceedings.mlr.press/v97/geifman19a.html).
""",
        "BENCHMARK_PROTOCOL.md": """# Future mechanistic benchmark schedule;NOT EXECUTED

Preserve003B definitions:MSOP Bernoulli independent deletion;randomly ordered whole
32-MSOP blocks accepted greedily toward target budget,EOF block may be shorter;DIFOP
always intact. Preserve10/25/50% and observed host-span reporting. These are simulated
distributions,not natural packet failure probabilities. Original captures never mutated.
A:uniform point removal matched exactly to B count per clean interval. B:fixed clean
membership with software provenance. C:same mask,native scan construction and exports.
No partial packets to equalize native observations. Clean controls mandatory.

Future development schedule:train clean plus A/B/C independent10/25% using3 train seeds;
validation clean/independent10/25% using3 different seeds. Avoid burst and50% model selection.
Calibration:clean/independent10/25%,three distinct seeds,reported mixture weights equal by
condition. Held-out robustness test:clean plus all three arms,both models,three severities,
five unseen seeds on held-out takes. Primary C/burst50 remains unseen in training,tuning
and calibration. Report its actual coverage transfer failure,not test-calibrated guarantees.
Separate training/model initialization seeds from corruption seeds in implementation.
Initialization seeds4040001/4040002/4040003,train-corruption4040101/102/103,
validation4040201/202/203,calibration4040301/302/303,and test4040401–405 are fixed
as complete integer lists in YAML. Packet-mask substream is
SeedSequence([domain_seed,role_code,take_local_index,loss_model_code,rate_index,replicate]);
it has NO arm code:the same mask is reused by B/C and defines A's retained-count budget.
Point sampling adds[77,clean_segment] to that domain;window sampling uses domain88.
Role codes train0/validation1/calibration2/test3;loss models independent0/burst1;rate
indices10%0/25%1/50%2;take_local_index is zero-based audited-order position. Initialization
uses only the dedicated initialization seed. Replicate is training epoch0..99 when
resampling augmentation,and evaluation replicate0 under each separate evaluation seed.
Every model shares the same masks per epoch/condition. IDs seed randomness only,never
enter recognition features. This is a future schedule,not data generated in004.

Estimated native replay counts per candidate future final test:40 test takes*(1+2*3*5)
=1240 replays;blocked32=>992. B/A share predecoded provenance and avoid extra native
replays. Count-matching includes empty intervals. On-demand masks and streaming metrics;
no permanent cloud per corruption. Validation/development schedules have smaller seed
counts but the final grid cannot be silently reduced after outcomes.
Before any operation:expanded scope approval,chosen provisional split review,and a
future development-only compute/zero-control pilot. No work is authorized by this plan.
""",
        "METRIC_DEFINITIONS.md": """# Metrics and missing-observation denominators

For each take t,each permitted anchor has weight1/n_t;normalize takes equally. Pool
weighted confusion counts across all four classes before Macro-F1. Never average
four-class Macro-F1 computed separately on a single-class take. Class F1=2TP/(2TP+FP+FN),
zero denominator convention0 and class support always shown. Balanced accuracy=mean
class recall;also precision,recall,confusion and paired degradation versus clean anchors.
Report actual observation span/duration,delivery count,unavailable decisions and clipping.

Forced metric:all decision anchors,including no-evidence train-prior fallback. Report
both supported-only diagnostic and all-anchor primary,not removal of unavailable cases.
Coverage=sum w*selected/sum w;unavailable windows force selected0. Risk=sum w*selected*
error/sum w*selected,undefined if nothing selected. Per-class coverage uses class labels
for evaluation only. Brier=sum_k(p_k-onehot_k)^2;NLL=-log p_true with numeric clipping
specified in implementation,not arbitrary classification-acceptance tolerances.

Prespecified coverages .5/.7/.9:deployment thresholds fit on calibration only. Under
unseen corruption report actual coverage and risk at these frozen thresholds. Separately,
retrospective score-ranked risk-coverage curves compare methods at common achievable
coverage without using test labels to rank;those quantiles are diagnostic,not frozen
deployable policies. Ties use stable anchor hashing,not class labels. If requested
coverage exceeds supported fraction,mark UNATTAINABLE;do not accept no-evidence inputs.

Forced AURC may rank all anchors including fallback errors;operational partial AURC
integrates only the achievable domain and reports its upper coverage limit. Compare
partial areas on the common domain with its width;never fill unavailable tail with zero
risk or compare differently normalized domains as equivalent. Latency/memory measured
in future resource pilot. No statistical risk guarantees from independent-frame assumptions.
""",
        "STATISTICAL_ANALYSIS_PLAN.md": """# Statistical analysis plan

One proposed primary comparison:full method minus strong embedding-GRU-D under native
50% burst,H2,all-anchor take-equal Macro-F1. Three model seeds are collapsed within
the same group/condition;five test corruption seeds are nested,not extra experimental
units. Paired effect in Macro-F1 percentage points;secondary A-B/B-C,clean degradation,
selective risk and per-class coverage. No practical margin is justified yet:NOT_ESTABLISHED.
Do not select a favourable threshold from003B geometry or final HAR outcomes. Supervision
must approve the meaningful change/cost criterion before test access;otherwise only a
bounded descriptive evaluation can be justified. Negative method results remain valid.

For an approved take-independent conditional analysis,paired class-stratified cluster
bootstrap resamples takes with all anchors,variants and seeds together,2000 replicates,
95% percentile interval of the pooled weighted-confusion statistic. Never bootstrap
overlapping windows independently. For larger block units,resample whole blocks;with
one block per class,within-class block bootstrap cannot estimate useful uncertainty.
Do not print a degenerate zero-width interval as evidence of precision.

Blocked candidate test has4 nominal groups:only16 paired group-swap allocations;smallest
two-sided exact permutation p is2/16=.125 under independent exchangeable groups. Actual
independence is unverified. The random-take candidate nominally has40 test takes but
shares acquisition contexts;these do not become40 independent sessions. No defensible
power calculation for Macro-F1 exists without paired outcome variability;do not derive
it from point counts. Future development-only variance assessment requires new execution
approval and must not inspect final test labels/predictions.

Illustrative calibration precision only:under independent binary group events and zero
failures,the one-sided95% bound1-.05^(1/n) is8.94% for n32,31.23% for n8/class,and52.71%
for n4. These are hypothetical group-event bounds,not observed errors or decision-level
selective-risk certificates. Correlations and selection can invalidate these assumptions.

Only one primary comparison is confirmatory. If inferential independence is accepted,
Holm adjustment over the separately declared secondary RQ family;report estimates and
intervals for every baseline/ablation rather than choosing a best test result. H1/H3,
coverage .5/.9,ROI and feature shortcuts are labelled secondary/exploratory. No claim
of equivalence from non-significance. Practical margin and final partition remain unresolved.
""",
        "ABLATION_PLAN.md": """# Controlled ablations

G:geometry encoder with mean/max pooling. GT:G+causal GRU. GS:G+spatial-quality pooling.
GA:G+temporal-availability/elapsed-time branch. Full:GT+spatial evidence+availability.
Full-forced versus Full-selective share logits/weights where possible;selection never
changes which forced anchors enter Macro-F1. Add a geometry-only MLP with approximately
the same added parameter count as evidence/time branches and equal tuning/training exposure.
All families see the same train corruptions,point budgets,causal anchors and optimization
budget. Report actual parameter/compute differences;do not hide canonical larger baselines.

Diagnostics,never normal inputs:absolute position only;acquisition order only;date only;
point count only;availability only;quality descriptors only;background/context-only views
where feasible. No fitting in004. Future diagnostics use train-only learning and held-out
evaluation with distinct reports. Centered versus uncentered geometry,remove angular/range
proxies,own-count exclusion,matched-count controls and class-wise coverage investigate
whether gains encode activity sparsity or furniture/order instead of robust evidence.
Background-only evaluation requires a defensible declared masking procedure;automatic
clean ROIs cannot silently supply oracle segmentation. Null and reversed ablations survive.
""",
        "COMPUTATIONAL_FEASIBILITY.md": """# Resource estimates and future validation pilot

Target hardware supplied by project:Ryzen9 8945HS,~32GB RAM,RTX4070 Laptop,~8GB VRAM.
No hardware performance or training throughput is measured in004. Candidate N1024,H2,
K10,Tcap32,batch8;typical estimated T16 for the memory calculation. AMP bf16 if runtime
supports it,otherwise fp16+GradScaler;all models share comparable precision/effective batch.
If batch8 exceeds memory,use batch2 with gradient accumulation4 for every neural family,
not only the candidate. Training100 epochs/patience10 is a future budget,not executed.

Compact model175815 parameters (optional selection+4161),about2.81MB at16bytes/parameter
for weights/gradients/optimizer-state estimate. Shared-MLP forward activations B8*T16*
N1024*(64+128+256)*2bytes=117440512bytes (~112MiB);backward/allocator/resampling/tree
buffers can multiply this substantially. A2–6GB training working-set scenario is an
unvalidated estimate,not a measured bound. Canonical PointNet with transform networks is
larger (order millions of parameters,implementation dependent);profile before committing.

Future approved development-only resource pilot:one training step then10 timing steps
per eligible family with synthetic tensors first,then development-only real observations;
verify masks/causality,VRAM high-water,CPU/RAM,latency including descriptor computation and
throughput. This plan does not authorize or execute training,even on synthetic tensors.
Cap local clean cache at declared RAM/disk budget;stream one take/condition,cache shared
clean provenance,retain compact masks,never every corrupted cloud.003B's~64min on six
takes includes metrics/IPC and cannot be scaled into a claimed HAR throughput benchmark.
""",
        "NOVELTY_CHECKPOINT.md": """# Focused novelty checkpoint

Reuse the existing81 eligible references:70 original+11 eligible additions;B008 remains
post-cutoff watchlist,not an82nd eligible work. CATALOGUE_REUSE.csv preserves exact IDs,
primary links and prior reading depth. No full literature search is repeated.

R033 GRU-D already uses missingness/time and decay. R039 QAN/R040 NAN establish learned
quality/feature aggregation. R043/R044 and B004 establish selective classification,
integrated reject heads and stronger confidence/margin baselines. B009 Calib3D overlaps
evidence-conditioned calibration. R017 and R066 overlap temporal HAR weighting/trust
(task/sensor/access differences remain). R026/R032 and B001/B002/B003/B012 cover corruption
and packet/sector streaming. An encoder+GRU+quality gate+rejection combination is not enough
to establish novelty. No competitor datasets,pretrained weights or code are imported.

Targeted verification only:GRU-D author preprintv2 (2016) accessible,distinct from journal
edition2018;mask/time/decay mechanism passages inspected. SelectiveNet official2019
proceedings abstract checked. CVF NAN access returned403 and PMC GRU-D browser check was
respected;reuse prior targeted review rather than claim new full access. No author-reported
accuracy is transferred here. Primary links in BASELINE_SPECIFICATION.md and catalogue.

Current primary contribution:controlled measurement/evaluation study plus an internal
reproducible packet-aware benchmark,conditional on defensible partitions and scope.
A new neural-method contribution requires future gains against strong baselines,matched
capacity and shortcut controls. Method failure leaves valid negative empirical findings;
architecture novelty is not forced. Disseminating a benchmark needs separate permissions.
""",
        "THREATS_TO_VALIDITY.md": """# Threats to validity

One annotated identity/room and shared session label;class/order blocks and background
are entangled. Nominal ten-take blocks do not establish stochastic independence. Pilot
exploration excludes six takes from held-out roles but does not erase shared acquisition
context. Calibration supports few independent groups;class-conditional selection and
out-of-distribution risk certificates are not justified. A good score can be a shortcut.

Full-scene evidence may mostly describe furniture. Sparse lying can be informative;
point count/occupancy may encode activity instead of reliability. Automatic track ROIs
are not body ground truth or deployable localization under native loss. Source refactor
and received-host clocks are not full historical or physical timing identity. Simulated
Bernoulli/block losses are scenario choices,not measured failure probabilities.

Window overlap,corruption seeds and repeated frames are not independent participants.
Merged scans mix observation spans;misassigned decision time can introduce future leakage.
Quality/selective heads can improve apparent risk by discarding an activity. Keep all
anchors and class coverage. PointNet capacity,augmentation exposure,tuning and calibration
budgets must be matched. No training result,physical channel truth or novelty is established.
""",
        "HANDOFF.md": """# Phase004 handoff

Status REVISION_REQUIRED. Review exact provisional assignment files locally and public
class/group summaries. Choose an honest within-context claim or obtain a defensible
independent acquisition design;do not label nominal chunks independent by assertion.
Resolve calibration/group precision and approve a meaningful Macro-F1 delta before
final-test access. The six exploratory takes remain development-only. No partition
has been approved/frozen. Broader reconstruction/corruption/training scope must be
confirmed before any future execution authorization;do not reopen existing six-take rights.

This package contains code/configuration and sanitized summaries,not detailed assignments,
participant identifiers,raw data or third-party decoder source. Verify ZIP CRC,internal
manifest and detached SHA. Historical phases remain unchanged. Stop after004;005 is not
authorized. No classifier has been instantiated/trained and no new corruption was generated.
""",
    }
    for name, text in docs.items():
        # Improve prose spacing without changing code/configuration or numeric findings.
        import re

        text = re.sub(r"([,;])(?=[A-Za-zÀ-ÿ])", r"\1 ", text)
        text = re.sub(
            r"\b(de|par|sur|fourni|reste|des|et|à|référence|font|uses|use|contains|with|has|All|all|plus|only|de|are|Phase|batch|model|and)(?=\d)",
            r"\1 ",
            text,
        )
        (REPORT / name).write_text(text, encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if (REPORT / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed protocol")
    config = load_config(ROOT / "configs/phase_004.yaml")
    baseline = {}
    for directory in sorted((ROOT / "reports").glob("phase_*")):
        if directory == REPORT:
            continue
        for p in directory.rglob("*"):
            if p.is_file():
                baseline[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    for p in (ROOT / "artifacts").glob("*"):
        if p.is_file() and p.name.startswith("phase_"):
            baseline[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    write_json(REPORT / "PRESERVATION_BASELINE.json", baseline)
    with (ROOT / config["metadata_source"]).open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    pilot_manifest = json.loads((ROOT / config["pilot_manifest"]).read_text(encoding="utf-8"))
    pilot = {r["row"]["take"] for r in pilot_manifest["selected"]}
    candidates = candidate_partitions(
        rows, pilot, config["seed"], config["block_size_takes"], config["embargo_takes_each_side"]
    )
    assignments = []
    summary = []
    for candidate in candidates:
        strategy = candidate[0]["strategy"]
        validate_partition(candidate, pilot, strategy == "acquisition_blocks")
        for row in candidate:
            assignments.append(
                {
                    key: row[key]
                    for key in [
                        "strategy",
                        "take",
                        "role",
                        "activity",
                        "acquisition_order",
                        "run",
                        "block",
                    ]
                }
            )
            assignments[-1].update(
                manifest_status="PROVISIONAL_NOT_APPROVED_NOT_FROZEN",
                config_sha256=config_hash(config),
            )
        for role in [*ROLES, "purged"]:
            for activity in CLASSES:
                subset = [r for r in candidate if r["role"] == role and r["activity"] == activity]
                summary.append(
                    {
                        "strategy": strategy,
                        "role": role,
                        "activity": activity,
                        "takes": len(subset),
                        "nominal_blocks": len({r["block"] for r in subset}),
                        "maximal_runs": len({r["run"] for r in subset}),
                        "potential_decision_anchors": sum(
                            decision_count(float(r["duration_session_s"])) for r in subset
                        ),
                        "status": "PROVISIONAL_NOT_APPROVED_NOT_FROZEN",
                    }
                )
    with (OUT / "candidate_assignments.local.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(assignments[0]))
        writer.writeheader()
        writer.writerows(assignments)
    with (REPORT / "CANDIDATE_PARTITION_SUMMARY.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    annotated = groups(rows, 10)
    stats = {
        "takes": len(rows),
        "classes": {a: sum(r["activity"] == a for r in rows) for a in CLASSES},
        "annotated_participants": len({r["participant_id"] for r in rows}),
        "rooms": len({r["room"] for r in rows}),
        "session_labels": len({r["session_id"] for r in rows}),
        "maximal_runs": len({r["run"] for r in annotated}),
        "pilot_count": len(pilot),
        "strict_maximal_run_four_class_four_role_split_feasible": False,
        "calibration_hypothetical_zero_event_upper95": {
            str(n): 1 - 0.05 ** (1 / n) for n in [4, 8, 32]
        },
        "minimum_two_sided_group_swap_p_with_four_groups": 2 / 2**4,
        "assignments_sha256": sha256_file(OUT / "candidate_assignments.local.csv"),
        "metadata_only_no_classifier_outcomes": True,
        "partition_approved": False,
        "adjacent_same_activity_pairs": sum(
            a["activity"] == b["activity"] for a, b in zip(rows, rows[1:], strict=False)
        ),
        "adjacent_pairs": len(rows) - 1,
    }
    write_json(REPORT / "METADATA_FEASIBILITY.json", stats)
    params = compact_parameter_count()
    write_json(
        REPORT / "PARAMETER_COUNTS.json",
        {
            "components": params,
            "total": sum(params.values()),
            "status": "Arithmetic only;not trained/profiled",
        },
    )
    # Reuse the existing eligible81 catalogue;do not create a new literature review.
    catalogue = []
    for name in [
        "reports/phase_002/VERIFIED_REFERENCES.csv",
        "reports/phase_002b/ADDITIONAL_VERIFIED_REFERENCES.csv",
    ]:
        with (ROOT / name).open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("eligible_at_cutoff", "True").lower() != "true":
                    continue
                catalogue.append(
                    {
                        "id": row["id"],
                        "title": row["title"],
                        "source": row.get("official_url") or row.get("official_metadata_url"),
                        "prior_reading_depth": row["review_level"],
                        "new_full_catalogue_review": False,
                    }
                )
    assert len(catalogue) == 81
    with (REPORT / "CATALOGUE_REUSE.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalogue[0]))
        writer.writeheader()
        writer.writerows(catalogue)
    read_paths = [
        *sorted((ROOT / "docs/decisions").glob("*.md")),
        *[
            ROOT / f"reports/{phase}/{filename}"
            for phase, filename in [
                ("phase_001", "LIMITATIONS.md"),
                ("phase_001", "SCIENTIFIC_FINDINGS.md"),
                ("phase_002", "CLOSEST_COMPETITORS.md"),
                ("phase_002b", "CLOSEST_COMPETITORS.md"),
                ("phase_002b", "RESEARCH_DECISION.md"),
                ("phase_003a", "SCIENTIFIC_DECISION.md"),
                ("phase_003a_r1", "SCIENTIFIC_DECISION.md"),
                ("phase_003b", "SCIENTIFIC_DECISION.md"),
            ]
        ],
    ]
    ledger = [
        {
            "path": p.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(p),
            "reading": "Current supervision/previous decision or targeted limitations/competitors",
        }
        for p in read_paths
    ]
    write_json(
        REPORT / "READING_LEDGER.json",
        {
            "local": ledger,
            "targeted_web": [
                {
                    "url": "https://arxiv.org/pdf/1606.01865",
                    "depth": "Mechanism passages,author preprintv2,2016;not claimed journal full review",
                },
                {
                    "url": "https://proceedings.mlr.press/v97/geifman19a.html",
                    "depth": "Official proceedings abstract",
                },
                {
                    "url": "https://openaccess.thecvf.com/content_cvpr_2017/html/Yang_Neural_Aggregation_Network_CVPR_2017_paper.html",
                    "depth": "Search/proceedings record;direct access403;reuse prior targeted review",
                },
                {
                    "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC5904216/",
                    "depth": "Browser check encountered;not bypassed",
                },
            ],
        },
    )
    checks = []
    logs = []
    for command in [
        ["-m", "pytest", "-q"],
        ["-m", "ruff", "check", "src", "scripts", "tests"],
        ["-m", "ruff", "format", "--check", "src", "scripts", "tests"],
    ]:
        run = subprocess.run(
            [sys.executable, *command],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        checks.append(
            {"command": " ".join([sys.executable, *command]), "exit_code": run.returncode}
        )
        logs.append(
            "COMMAND: "
            + checks[-1]["command"]
            + "\n"
            + run.stdout
            + run.stderr
            + "\nEXIT_CODE: "
            + str(run.returncode)
        )
    (REPORT / "TEST_RESULTS.txt").write_text(
        "\n\n".join(logs)
        + "\nNo models instantiated or trained. Authoring Ruff findings were corrected before final checks.\n",
        encoding="utf-8",
    )
    if any(row["exit_code"] for row in checks):
        raise RuntimeError("Checks failed")
    import re

    matched = re.search(r"(\d+) passed", logs[0])
    if not matched:
        raise ValueError("Missing actual pytest count")
    test_count = int(matched.group(1))
    documents(summary, stats, params, test_count)
    preservation = verify_history(ROOT, baseline)
    for name, digest in {
        "data/raw/archives/WorkLiDAR-201 Dataset.rar": "2eab58751f37b1db59a8f3e7ab2e7049b4eed49771cb24740471182b9399c0ea",
        "references/WorkLidar201.pdf": "d1bb57d1da3cb6ed7b5786ab0c47b260abc40a8ade242ae2be3d8f407ad7576f",
    }.items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError("Original resource changed")
    preservation["original_archive_manuscript_unchanged"] = True
    write_json(REPORT / "PRESERVATION_RESULT.json", preservation)
    provenance = {
        "phase": "004",
        "date": "2026-11-30",
        "timezone": "Africa/Casablanca",
        "created_utc": datetime.now(UTC).isoformat(),
        "code": code_version(ROOT),
        "config_sha256": config_hash(config),
        "metadata_sha256": sha256_file(ROOT / config["metadata_source"]),
        "pilot_manifest_sha256": sha256_file(ROOT / config["pilot_manifest"]),
        "checks": checks,
        "status": "REVISION_REQUIRED",
        "python": sys.version,
        "dependencies": {
            n: importlib.metadata.version(n)
            for n in ["numpy", "pandas", "pytest", "ruff", "PyYAML"]
        },
        "no_training": True,
        "no_classifier_instantiation": True,
        "no_new_corruptions": True,
        "no_expanded_reconstruction": True,
        "no_raw_recordings_opened_for_decoding": True,
        "partitions_provisional": True,
        "test_partition_approved_or_frozen": False,
        "no_phase_005": True,
        "external_data_transmitted": False,
        "existing_catalogue_eligible_count": 81,
        "tests_passed": test_count,
        "remaining_conditions": [
            "Independent-block claim scope",
            "Calibration/group precision",
            "Practical Macro-F1 delta approval",
            "Future201-take operation-specific permission before execution",
        ],
    }
    write_json(REPORT / "RUN_PROVENANCE.json", provenance)
    acceptance = {
        "status": "REVISION_REQUIRED",
        "phase": "004",
        "protocol_preparation_complete": True,
        "criteria": {
            "historical_preservation": True,
            "testable_RQs": True,
            "explicit_inference": True,
            "pilot_excluded_from_test": True,
            "candidate_class_group_support_documented": True,
            "leakage_tests_pass": True,
            "fair_baselines_ablations": True,
            "mathematical_method": True,
            "empty_decisions_accounted": True,
            "statistical_assumptions_explicit": True,
            "governance_scopes_documented": True,
            "no_novelty_claim": True,
            "no_training": True,
            "no_full_dataset_corruption": True,
            "no_final_partition_frozen": True,
            "tests_Ruff_pass": True,
        },
        "unresolved_scientific_requirements": [
            "Defensible independent acquisition support",
            "Adequate calibration/group precision",
            "Meaningful effect margin",
        ],
        "archive_validation": "artifacts/phase_004_review.zip.validation.json",
        "phase_005_authorized": False,
        "tests_passed": test_count,
    }
    write_json(REPORT / "ACCEPTANCE.json", acceptance)
    result = package(ROOT / "artifacts/phase_004_review.zip")
    result.update(verify_history(ROOT, baseline))
    write_json(ROOT / "artifacts/phase_004_review.zip.validation.json", result)
    print(
        json.dumps(
            {"status": "REVISION_REQUIRED", "feasibility": stats, "artifact": result}, indent=2
        )
    )


if __name__ == "__main__":
    main()
