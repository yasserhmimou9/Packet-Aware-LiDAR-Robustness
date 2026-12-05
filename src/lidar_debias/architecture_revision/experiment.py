"""Paired frozen-backbone optimization; no held-out observation access."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from lidar_debias.architecture_revision.models import Aggregator
from lidar_debias.development.pipeline import stable_seed
from lidar_debias.training.metrics import metrics


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def load(folder, role):
    meta = dict(np.load(folder / f"{role}_metadata.local.npz"))
    h = np.load(folder / f"{role}_h.npy", mmap_mode="r")
    data = [torch.from_numpy(np.array(h)).cuda()]
    data += [torch.from_numpy(meta[key]).cuda() for key in ["mask", "spatial", "temporal"]]
    meta["gpu"] = data
    meta["target"] = torch.from_numpy(meta["labels"]).cuda()
    return meta


def evaluate(model, data, conditions, batch=128):
    model.eval()
    probabilities = []
    start = time.perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(data["labels"]), batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*(x[offset : offset + batch] for x in data["gpu"]))
            probabilities.append(logits.float().softmax(-1).cpu().numpy())
    probs = np.concatenate(probabilities)
    result = {}
    for condition in conditions:
        choose = data["conditions"] == condition
        result[condition] = metrics(
            data["labels"][choose], probs[choose].argmax(1), data["takes"][choose]
        )
    return {
        "score": float(np.mean([r["macro_f1"] for r in result.values()])),
        "conditions": result,
        "seconds": time.perf_counter() - start,
    }, probs


def train_all(root, config):
    out = Path(root) / "outputs/phase_007"
    for seed in config["seeds"]:
        folder = out / "embeddings" / str(seed)
        assert (folder / "complete.json").exists()
        train = load(folder, "train")
        val = load(folder, "validation")
        # Training cache order is anchor-major, with seven adjacent condition variants.
        assert len(train["labels"]) % 7 == 0
        anchors = len(train["labels"]) // 7
        takes = train["takes"][::7]
        labels = train["labels"][::7]
        unique, counts = np.unique(takes, return_counts=True)
        sizes = dict(zip(unique, counts, strict=True))
        class_counts = {c: len(np.unique(takes[labels == c])) for c in range(4)}
        weights = torch.tensor(
            [
                anchors / (4 * class_counts[int(c)] * sizes[t])
                for c, t in zip(labels, takes, strict=True)
            ],
            device="cuda",
        )
        within = {}
        shifts = []
        for take in takes:
            anchor = within.get(take, 0)
            shifts.append(stable_seed(6060000, take, anchor) % 7)
            within[take] = anchor + 1
        shifts = np.array(shifts)
        for family in config["candidates"]:
            for lr in config["learning_rates"]:
                run = out / "runs" / f"{family}_s{seed}_lr{lr:g}"
                run.mkdir(parents=True, exist_ok=True)
                if (run / "complete.json").exists():
                    continue
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                model = Aggregator(family).cuda()
                if family == "GRUD":
                    choose = train["conditions"] == "clean"
                    h, mask = train["gpu"][0][choose], train["gpu"][1][choose]
                    model.embedding_mean.copy_(h[mask].mean(0))
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
                history = []
                best = -1.0
                best_epoch = 0
                first_epoch = 1
                if (run / "last.pt").exists():
                    saved = torch.load(run / "last.pt", weights_only=False)
                    model.load_state_dict(saved["model"])
                    optimizer.load_state_dict(saved["optimizer"])
                    torch.set_rng_state(saved["cpu_rng"].cpu())
                    torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
                    history, best, best_epoch = saved["history"], saved["best"], saved["best_epoch"]
                    first_epoch = saved["epoch"] + 1
                started = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                for epoch in range(first_epoch, 43):
                    epstart = time.perf_counter()
                    model.train()
                    rng = np.random.default_rng(seed + epoch)
                    order = rng.permutation(anchors)
                    offsets = np.arange(anchors) * 7 + (shifts + epoch - 1) % 7
                    losses = []
                    for offset in range(0, anchors, 64):
                        anchor_ids = order[offset : offset + 64]
                        ids = offsets[anchor_ids]
                        optimizer.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(*(x[ids] for x in train["gpu"]))
                            loss = (
                                F.cross_entropy(
                                    logits.float(), train["target"][ids], reduction="none"
                                )
                                * weights[anchor_ids]
                            ).mean()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
                        optimizer.step()
                        model.project_parameters()
                        losses.append(float(loss.detach()))
                    result, probs = evaluate(model, val, config["conditions"])
                    if result["score"] > best:
                        best, best_epoch = result["score"], epoch
                        torch.save(
                            {
                                "model": model.state_dict(),
                                "epoch": epoch,
                                "seed": seed,
                                "family": family,
                                "learning_rate": lr,
                            },
                            run / "best.pt",
                        )
                        np.savez(
                            run / "validation_predictions.local.npz",
                            probabilities=probs,
                            targets=val["labels"],
                            takes=val["takes"],
                            conditions=val["conditions"],
                        )
                        write(run / "best_metrics.json", result)
                    history.append(
                        {
                            "epoch": epoch,
                            "training_loss": float(np.mean(losses)),
                            "validation_score": result["score"],
                            "seconds": time.perf_counter() - epstart,
                        }
                    )
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "cpu_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state(),
                            "history": history,
                            "best": best,
                            "best_epoch": best_epoch,
                            "epoch": epoch,
                        },
                        run / "last.tmp.pt",
                    )
                    (run / "last.tmp.pt").replace(run / "last.pt")
                    write(run / "history.json", history)
                    if epoch % 7 == 0:
                        print(
                            f"{family} seed={seed} lr={lr} epoch={epoch} "
                            f"val={result['score']:.6f} best={best:.6f}",
                            flush=True,
                        )
                    if epoch >= 14 and epoch - best_epoch >= 10:
                        break
                write(
                    run / "complete.json",
                    {
                        "family": family,
                        "seed": seed,
                        "learning_rate": lr,
                        "epochs": history[-1]["epoch"],
                        "best_epoch": best_epoch,
                        "score": best,
                        "seconds": time.perf_counter() - started,
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    },
                )
                print(f"COMPLETE {run.name}: {best:.6f}", flush=True)
                del model, optimizer
                torch.cuda.empty_cache()
        del train, val
        torch.cuda.empty_cache()
