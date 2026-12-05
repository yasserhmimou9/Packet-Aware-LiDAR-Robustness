"""Separate elapsed, age and residual-gate sensitivity without refitting."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.6,max_split_size_mb:128"

import json

import torch
from analyze_phase_007 import analyze
from run_phase_007 import OUT, setup, write

from lidar_debias.architecture_revision.experiment import evaluate, load
from lidar_debias.architecture_revision.models import Aggregator


def main():
    config, _, _ = setup()
    selection = analyze()
    results = []
    lr = selection["selected"]["P5"]["lr"]
    for seed in config["seeds"]:
        data = load(OUT / "embeddings" / str(seed), "validation")
        model = Aggregator("P5").cuda().eval()
        saved = torch.load(OUT / "runs" / f"P5_s{seed}_lr{lr:g}" / "best.pt", weights_only=False)[
            "model"
        ]
        for name in ["original", "no_elapsed", "no_age", "neither", "closed_gate"]:
            model.load_state_dict(saved)
            with torch.no_grad():
                if name in ["no_elapsed", "neither"]:
                    model.elapsed.zero_()
                if name in ["no_age", "neither"]:
                    model.age.zero_()
                if name == "closed_gate":
                    model.gate.zero_()
            result, _ = evaluate(model, data, config["conditions"])
            results.append(
                {
                    "seed": seed,
                    "intervention": name,
                    "score": result["score"],
                    "conditions": result["conditions"],
                    "gate": float(model.gate.detach()),
                    "elapsed_coefficient": float(model.elapsed.detach()),
                    "age_coefficient": float(model.age.detach()),
                }
            )
        del model, data
        torch.cuda.empty_cache()
    write(OUT / "p5_interventions.json", {"retrained": False, "results": results})
    print(
        json.dumps(
            [
                {
                    "seed": r["seed"],
                    "intervention": r["intervention"],
                    "score": r["score"],
                    "gate": r["gate"],
                    "elapsed": r["elapsed_coefficient"],
                    "age": r["age_coefficient"],
                }
                for r in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
