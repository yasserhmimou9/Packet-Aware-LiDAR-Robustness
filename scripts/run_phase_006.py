"""Resumable prespecified development benchmark;no calibration or test observations."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
import pickle
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from finalize_phase_003a import process_resources
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader

from lidar_debias.decoder_validation.governance import deny_network
from lidar_debias.development.models import parameters
from lidar_debias.development.pipeline import stable_seed
from lidar_debias.reproducibility import code_version, sha256_file
from lidar_debias.training.access import DevelopmentScope
from lidar_debias.training.data import (
    CachedDataset,
    collate,
    fit_normalizer,
    load_metadata,
    summaries,
)
from lidar_debias.training.metrics import conditions_metrics, metrics
from lidar_debias.training.models import make_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_006"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def telemetry():
    run = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw,clocks.sm",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return dict(
        elapsed_process_cpu_seconds=time.process_time(),
        process=process_resources(SimpleNamespace(_handle=-1)),
        free_disk_bytes=shutil.disk_usage(ROOT).free,
        gpu_csv=run.stdout.strip(),
        gpu_exit_code=run.returncode,
    )


def seed(value):
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.use_deterministic_algorithms(True)


def loader(dataset, batch, shuffle=False, run_seed=0):
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(run_seed),
    )


def transfer(features):
    return {k: v.cuda(non_blocking=True) for k, v in features.items()}


def repeat_batches(dataset, batch_size, run_seed):
    while True:
        yield from loader(dataset, batch_size, True, run_seed)


def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported())


def update(model, optimizer, batch):
    features, target, weight, _ = batch
    features = transfer(features)
    target = target.cuda(non_blocking=True)
    weight = weight.cuda(non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with autocast():
        logits = model(features)
        ce = torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
        objective = (ce * weight).mean()
        if hasattr(model, "regularization"):
            objective = objective + model.regularization
    objective.backward()
    if not torch.isfinite(objective) or any(
        not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    ):
        raise FloatingPointError("Nonfinite loss or gradient")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
    optimizer.step()
    return float((ce.detach() * weight).sum()), len(target), float(norm)


@torch.no_grad()
def evaluate(model, dataset, batch_size):
    model.eval()
    predictions = []
    targets = []
    indexes = []
    latencies = []
    losses = []
    for features, target, _, index in loader(dataset, batch_size):
        features = transfer(features)
        torch.cuda.synchronize()
        beg = time.perf_counter()
        with autocast():
            logits = model(features)
        torch.cuda.synchronize()
        latencies.append(time.perf_counter() - beg)
        probability = logits.float().softmax(-1).cpu().numpy()
        assert np.isfinite(probability).all()
        predictions.append(probability)
        targets.extend(target.tolist())
        indexes.extend(index.tolist())
        losses.extend(
            torch.nn.functional.cross_entropy(
                logits.float().cpu(), target, reduction="none"
            ).tolist()
        )
    probability = np.concatenate(predictions)
    outcomes, takes, conditions = conditions_metrics(dataset, indexes, targets, probability)
    loss = float(
        np.mean(
            [
                np.mean(np.array(losses)[(takes == take) & (conditions == condition)])
                for take in np.unique(takes)
                for condition in dataset.conditions
            ]
        )
    )
    return dict(
        score=float(np.mean([m["macro_f1"] for m in outcomes.values()])),
        loss=loss,
        conditions=outcomes,
        inference_seconds=sum(latencies),
        windows=len(targets),
    ), dict(
        probabilities=probability,
        targets=np.array(targets),
        indexes=np.array(indexes),
        takes=takes,
        conditions=conditions,
    )


@torch.no_grad()
def embedding_mean(model, clean_dataset, batch_size):
    model.eval()
    total = torch.zeros(128, device="cuda", dtype=torch.float64)
    count = 0
    for features, _, _, _ in loader(clean_dataset, batch_size):
        features = transfer(features)
        with autocast():
            emb = model.encoder(features["points"], features["point_valid"])
        present = features["observation_mask"]
        total += emb[present].double().sum(0)
        count += int(present.sum())
    model.embedding_mean.copy_((total / max(1, count)).float())
    return count


def benchmark(train, cfg):
    destination = OUT / "throughput_benchmark.json"
    if destination.exists():
        return read(destination)
    records = {}
    for family in cfg["neural_models"]:
        candidates = []
        for batch_size in cfg["batch_candidates"]:
            seed(cfg["seed"])
            model = make_model(family).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            torch.cuda.reset_peak_memory_stats()
            try:
                stream = iter(loader(train, batch_size, True, cfg["seed"]))
                for _ in range(2):
                    update(model, optimizer, next(stream))
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                okay = peak < 0.80 * torch.cuda.get_device_properties(0).total_memory
                candidates.append(
                    dict(batch_size=batch_size, passed=okay, peak_allocated_bytes=peak)
                )
            except torch.cuda.OutOfMemoryError:
                candidates.append(
                    dict(batch_size=batch_size, passed=False, reason="CUDA_OUT_OF_MEMORY")
                )
            finally:
                del model, optimizer
                torch.cuda.empty_cache()
        selected = max(r["batch_size"] for r in candidates if r["passed"])
        seed(cfg["seed"])
        model = make_model(family).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        train.epoch = 0
        stream = repeat_batches(train, selected, cfg["seed"])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        samples = 0
        thermal = []
        for step in range(cfg["throughput_probe_steps"]):
            _, number, _ = update(model, optimizer, next(stream))
            samples += number
            if step % 20 == 0:
                thermal.append(telemetry())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        records[family] = dict(
            batch_size=selected,
            candidates=candidates,
            steps=cfg["throughput_probe_steps"],
            samples=samples,
            wall_seconds=elapsed,
            end_to_end_windows_per_second=samples / elapsed,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            thermal_samples=thermal,
            parameters=parameters(model),
            precision="bfloat16" if torch.cuda.is_bf16_supported() else "float32",
        )
        del model, optimizer, stream
        torch.cuda.empty_cache()
        write(OUT / "throughput_progress.json", records)
        print(
            json.dumps(
                dict(benchmark=family, windows_per_second=samples / elapsed, batch=selected)
            ),
            flush=True,
        )
    write(destination, records)
    return records


def train_run(
    family,
    stage,
    run_seed,
    lr,
    max_epochs,
    train,
    validation,
    clean,
    cfg,
    batch_size,
    train_all=None,
):
    name = f"{family}_{stage}_s{run_seed}_lr{lr:g}"
    folder = OUT / "checkpoints" / name
    folder.mkdir(exist_ok=True)
    result_path = folder / "result.json"
    if result_path.exists():
        return read(result_path)
    seed(run_seed)
    model = make_model(family).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    start_epoch = 0
    best = -1.0
    best_epoch = -1
    history = []
    total_seconds = 0.0
    resume = folder / "last.pt"
    if resume.exists():
        state = torch.load(resume, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"] + 1
        best = state["best"]
        best_epoch = state["best_epoch"]
        history = state["history"]
        total_seconds = state["seconds"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, max_epochs):
        begin = time.perf_counter()
        train.epoch = epoch
        mean_count = embedding_mean(model, clean, batch_size) if family == "grud" else 0
        model.train()
        loss_sum = 0.0
        samples = 0
        max_norm = 0.0
        for batch in loader(train, batch_size, True, run_seed + epoch):
            loss, n, norm = update(model, optimizer, batch)
            loss_sum += loss
            samples += n
            max_norm = max(max_norm, norm)
        torch.cuda.synchronize()
        training_seconds = time.perf_counter() - begin
        evaluated, prediction = evaluate(model, validation, batch_size)
        elapsed = time.perf_counter() - begin
        total_seconds += elapsed
        row = dict(
            epoch=epoch + 1,
            train_loss=loss_sum / samples,
            validation_loss=evaluated["loss"],
            validation_score=evaluated["score"],
            training_seconds=training_seconds,
            epoch_seconds=elapsed,
            samples=samples,
            max_gradient_norm=max_norm,
            mean_fit_observations=mean_count,
            resources=telemetry(),
        )
        history.append(row)
        if evaluated["score"] > best + 1e-12:
            best = evaluated["score"]
            best_epoch = epoch
            torch.save(
                dict(
                    model=model.state_dict(), family=family, seed=run_seed, lr=lr, epoch=epoch + 1
                ),
                folder / "best.pt",
            )
            write(folder / "best_metrics.json", evaluated)
            np.savez(folder / "validation_predictions.local.npz", **prediction)
        checkpoint = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=epoch,
            best=best,
            best_epoch=best_epoch,
            history=history,
            seconds=total_seconds,
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
        )
        temp = folder / "last.tmp.pt"
        torch.save(checkpoint, temp)
        temp.replace(resume)
        write(folder / "history.json", history)
        write(
            OUT / "training_progress.json",
            dict(
                run=name,
                epoch=epoch + 1,
                maximum_epochs=max_epochs,
                best_validation_macro_f1=best,
                elapsed_seconds=total_seconds,
            ),
        )
        print(json.dumps(dict(run=name, **row)), flush=True)
        if epoch - best_epoch >= cfg["early_stopping_patience"]:
            break
    full_training_metrics = None
    if stage == "final" and train_all is not None:
        best_state = torch.load(folder / "best.pt", weights_only=False)
        model.load_state_dict(best_state["model"])
        full_training_metrics, training_predictions = evaluate(model, train_all, batch_size)
        np.savez(folder / "training_predictions.local.npz", **training_predictions)
    record = dict(
        name=name,
        family=family,
        stage=stage,
        seed=run_seed,
        learning_rate=lr,
        epochs=len(history),
        best_epoch=best_epoch + 1,
        best_validation_score=best,
        duration_seconds=total_seconds,
        parameters=parameters(model),
        batch_size=batch_size,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        checkpoint_sha256=sha256_file(folder / "best.pt"),
        completed=True,
        best_metrics=read(folder / "best_metrics.json"),
        full_training_metrics=full_training_metrics,
    )
    write(result_path, record)
    del model, optimizer
    torch.cuda.empty_cache()
    return record


def classical(metas, normalizer, cfg, train_all, validation):
    summary_path = OUT / "classical_results.json"
    if summary_path.exists():
        return read(summary_path)
    xtrain = np.stack([summaries(train_all[i][0]) for i in range(len(train_all))])
    xval = np.stack([summaries(validation[i][0]) for i in range(len(validation))])
    yt = np.array([train_all.resolve(i)[0]["label"] for i in range(len(train_all))])
    yv = np.array([validation.resolve(i)[0]["label"] for i in range(len(validation))])
    weights = []
    for i in range(len(train_all)):
        m, _, _ = train_all.resolve(i)
        weights.append(
            1 / (4 * train_all.counts[m["activity"]] * m["anchors"] * len(cfg["conditions"]))
        )
    records = []
    attempts = []
    for family in ["prior", "random_forest"]:
        candidates = []
        for leaf in [0] if family == "prior" else cfg["rf_min_leaf_candidates"]:
            begin = time.perf_counter()
            if family == "prior":
                prior = np.bincount(yt, weights=weights, minlength=4)
                prior /= prior.sum()
                prior = np.round(prior, 12)
                prior /= prior.sum()
                probability = np.tile(prior, (len(yv), 1))
            else:
                model = RandomForestClassifier(
                    n_estimators=cfg["rf_trees"],
                    min_samples_leaf=leaf,
                    max_features="sqrt",
                    random_state=cfg["tuning_seed"],
                    n_jobs=4,
                )
                model.fit(xtrain, yt, sample_weight=weights)
                probability = model.predict_proba(xval)
            outcomes, _, _ = conditions_metrics(validation, np.arange(len(yv)), yv, probability)
            score = float(np.mean([v["macro_f1"] for v in outcomes.values()]))
            candidates.append((score, leaf))
            attempts.append(
                dict(
                    family=family,
                    stage="tune",
                    seed=0 if family == "prior" else cfg["tuning_seed"],
                    leaf=leaf,
                    score=score,
                    seconds=time.perf_counter() - begin,
                )
            )
        selected = sorted(candidates, key=lambda item: (-item[0], item[1]))[0][1]
        for run_seed in [0] if family == "prior" else cfg["final_seeds"]:
            begin = time.perf_counter()
            if family == "prior":
                probability = np.tile(prior, (len(yv), 1))
            else:
                model = RandomForestClassifier(
                    n_estimators=cfg["rf_trees"],
                    min_samples_leaf=selected,
                    max_features="sqrt",
                    random_state=run_seed,
                    n_jobs=4,
                )
                model.fit(xtrain, yt, sample_weight=weights)
                with (OUT / "checkpoints" / f"random_forest_s{run_seed}.pkl").open("wb") as stream:
                    pickle.dump(model, stream)
                fit_seconds = time.perf_counter() - begin
                inference_start = time.perf_counter()
                probability = model.predict_proba(xval)
            if family == "prior":
                fit_seconds = 0.0
                inference_start = begin
            inference_seconds = time.perf_counter() - inference_start
            train_probability = (
                np.tile(prior, (len(yt), 1)) if family == "prior" else model.predict_proba(xtrain)
            )
            train_loss = float(
                np.average(
                    -np.log(np.maximum(train_probability[np.arange(len(yt)), yt], 1e-12)),
                    weights=weights,
                )
            )
            outcomes, takes, conditions = conditions_metrics(
                validation, np.arange(len(yv)), yv, probability
            )
            log_losses = -np.log(np.maximum(probability[np.arange(len(yv)), yv], 1e-12))
            validation_loss = float(
                np.mean(
                    [
                        log_losses[(takes == take) & (conditions == condition)].mean()
                        for take in np.unique(takes)
                        for condition in cfg["conditions"]
                    ]
                )
            )
            training_outcomes, _, _ = conditions_metrics(
                train_all, np.arange(len(yt)), yt, train_probability
            )
            np.savez(
                OUT / "checkpoints" / f"{family}_s{run_seed}_validation.local.npz",
                probabilities=probability,
                targets=yv,
                takes=takes,
                conditions=conditions,
            )
            records.append(
                dict(
                    family=family,
                    seed=run_seed,
                    leaf=selected,
                    conditions=outcomes,
                    duration_seconds=time.perf_counter() - begin,
                    training_seconds=fit_seconds,
                    inference_seconds=inference_seconds,
                    training_loss=train_loss,
                    validation_loss=validation_loss,
                    training_conditions=training_outcomes,
                    feature_count=xtrain.shape[1],
                    parameters=4 if family == "prior" else None,
                    tree_nodes=0
                    if family == "prior"
                    else sum(tree.tree_.node_count for tree in model.estimators_),
                    inference_note="RF/class-prior predictions are CPU operations",
                )
            )
    # Diagnostic features are isolated and never concatenated into recognition inputs.
    diagnostics = []
    for group in [
        "point_count",
        "availability",
        "spatial",
        "temporal",
        "absolute_position",
        "acquisition_order_date",
    ]:
        xx = []
        zz = []
        yt_diag = []
        yv_diag = []
        wt = []
        val_indexes = []
        for dataset, destination, targets in [(train_all, xx, yt_diag), (validation, zz, yv_diag)]:
            for i in range(len(dataset)):
                meta, offset, condition = dataset.resolve(i)
                if (
                    group in {"absolute_position", "acquisition_order_date"}
                    and condition != "clean"
                ):
                    continue
                f = dataset[i][0]
                d = meta["diagnostics"][offset]
                if group == "point_count":
                    value = d[:4]
                elif group == "availability":
                    value = d[4:6]
                elif group in {"spatial", "temporal"}:
                    event = f["observation_mask"] | f["temporal"].abs().any(-1)
                    length = int(torch.nonzero(event)[-1]) + 1 if event.any() else 1
                    values = f[group][:length].numpy()
                    value = np.r_[values.mean(0), values.std(0)]
                elif group == "absolute_position":
                    value = d[6:9]
                else:
                    value = np.array([meta["acquisition_order"], meta["date_ordinal"]])
                destination.append(value)
                targets.append(meta["label"])
                if dataset is train_all:
                    wt.append(weights[i])
                else:
                    val_indexes.append(i)
        diagnostic = RandomForestClassifier(
            n_estimators=cfg["diagnostic_trees"],
            min_samples_leaf=3,
            random_state=cfg["tuning_seed"],
            n_jobs=4,
        )
        diagnostic.fit(np.nan_to_num(xx), yt_diag, sample_weight=wt)
        prediction = diagnostic.predict(np.nan_to_num(zz))
        takes = np.array([validation.resolve(i)[0]["take"] for i in val_indexes])
        outcome = metrics(yv_diag, prediction, takes)
        diagnostics.append(
            dict(
                diagnostic=group,
                scope="clean_only"
                if group in {"absolute_position", "acquisition_order_date"}
                else "all_development_conditions",
                **outcome,
            )
        )
    record = dict(models=records, tuning_attempts=attempts, diagnostics=diagnostics)
    write(summary_path, record)
    return record


def main():
    process_begin = time.perf_counter()
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["benchmark", "train", "all"], default="all")
    args = parser.parse_args()
    assert (OUT / "cache_complete.json").exists()
    cfg = yaml.safe_load((ROOT / "configs/phase_006.yaml").read_text())
    assignments = read(ROOT / cfg["partition_source"])
    assert (
        sha256_file(ROOT / cfg["partition_source"])
        == read(OUT / "cache_gate.local.json")["partition_sha256"]
    )
    scope = DevelopmentScope(ROOT, assignments)
    scope.audit()
    metas = load_metadata(ROOT, assignments, scope)
    seeds_by_role = {
        role: {
            stable_seed(
                cfg["mask_seed_train"] if role == "train" else cfg["mask_seed_validation"],
                m["take"],
            )
            for m in metas
            if m["role"] == role
        }
        for role in ["train", "validation"]
    }
    assert seeds_by_role["train"].isdisjoint(seeds_by_role["validation"])
    assert sum(m["role"] == "train" for m in metas) == 72
    assert sum(m["role"] == "validation" for m in metas) == 31
    cache_manifest = {}
    for meta in metas:
        for name, expected in meta["cache_sha256"].items():
            assert sha256_file(meta["folder"] / name) == expected
        cache_manifest[meta["take"]] = dict(
            role=meta["role"],
            cache_sha256=meta["cache_sha256"],
            inputs_sha256=meta["inputs_sha256"],
        )
    write(OUT / "training_input_manifest.local.json", cache_manifest)
    import csv
    from datetime import date

    metadata = {
        r["take"]: r
        for r in csv.DictReader(
            (ROOT / "outputs/phase_001/tables/take_inventory.csv").open(encoding="utf-8")
        )
    }
    for m in metas:
        m["acquisition_order"] = int(metadata[m["take"]]["acquisition_order"])
        m["date_ordinal"] = date.fromisoformat(metadata[m["take"]]["day"]).toordinal()
    normalizer = fit_normalizer(metas)
    write(OUT / "normalizer.local.json", normalizer)
    train = CachedDataset(metas, normalizer, cfg["conditions"], "train", True)
    clean = CachedDataset(metas, normalizer, cfg["conditions"], "train", clean_only=True)
    train_all = CachedDataset(metas, normalizer, cfg["conditions"], "train")
    validation = CachedDataset(metas, normalizer, cfg["conditions"], "validation")
    gate = dict(
        config_sha256=sha256_file(ROOT / "configs/phase_006.yaml"),
        source=code_version(ROOT),
        normalization_sha256=sha256_file(OUT / "normalizer.local.json"),
        training_input_manifest_sha256=sha256_file(OUT / "training_input_manifest.local.json"),
        cache_gate_sha256=sha256_file(OUT / "cache_gate.local.json"),
        counts=dict(
            training_takes=72,
            validation_takes=31,
            train_anchors=len(train),
            validation_windows=len(validation),
        ),
        roles=scope.audit(),
        corruption_seed_domains_disjoint=True,
    )
    gate_path = OUT / "training_gate.json"
    if gate_path.exists():
        assert read(gate_path) == gate
    else:
        write(gate_path, gate)
    snapshot = OUT / "source_snapshot"
    for name, expected in gate["source"]["source_file_sha256"].items():
        destination = snapshot / name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, destination)
        assert sha256_file(destination) == expected
    # The optional early training-only probe owns the GPU until its atomic result exists.
    while (OUT / "resource_benchmark_gate.json").exists() and not (
        OUT / "throughput_benchmark.json"
    ).exists():
        time.sleep(5)
    probes = benchmark(train, cfg)
    if args.stage == "benchmark":
        return
    classical(metas, normalizer, cfg, train_all, validation)
    runs = []
    for family in cfg["neural_models"]:
        tuning = []
        for lr in cfg["learning_rates"]:
            attempt = train_run(
                family,
                "tune",
                cfg["tuning_seed"],
                lr,
                cfg["tuning_max_epochs"],
                train,
                validation,
                clean,
                cfg,
                probes[family]["batch_size"],
            )
            runs.append(attempt)
            tuning.append(attempt)
            write(OUT / "run_registry.json", runs)
        selected = sorted(tuning, key=lambda r: (-r["best_validation_score"], r["learning_rate"]))[
            0
        ]
        write(
            OUT / f"selection_{family}.json",
            dict(
                policy=cfg["selection"],
                selected_learning_rate=selected["learning_rate"],
                candidates=tuning,
            ),
        )
        for run_seed in cfg["final_seeds"]:
            record = train_run(
                family,
                "final",
                run_seed,
                selected["learning_rate"],
                cfg["final_max_epochs"],
                train,
                validation,
                clean,
                cfg,
                probes[family]["batch_size"],
                train_all,
            )
            runs.append(record)
            write(OUT / "run_registry.json", runs)
    write(
        OUT / "training_complete.json",
        dict(
            runs=len(runs),
            roles=scope.audit(),
            training_gate_sha256=sha256_file(gate_path),
            process_wall_seconds=time.perf_counter() - process_begin,
            final_resources=telemetry(),
        ),
    )
    assert (
        sha256_file(ROOT / cfg["partition_source"])
        == read(OUT / "cache_gate.local.json")["partition_sha256"]
    )


if __name__ == "__main__":
    try:
        with deny_network():
            main()
    except Exception as error:
        write(
            OUT / f"technical_failure_{time.time_ns()}.json",
            dict(
                type=type(error).__name__,
                message=str(error),
                last_progress=read(OUT / "training_progress.json")
                if (OUT / "training_progress.json").exists()
                else None,
            ),
        )
        raise
