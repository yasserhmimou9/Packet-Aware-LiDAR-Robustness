"""Apply the frozen selection rule to all paired runs, never a best seed."""

import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_007"


def analyze():
    config = yaml.safe_load((ROOT / "configs/phase_007.yaml").read_text())
    selected = {}
    for family in config["candidates"]:
        candidates = []
        for lr in config["learning_rates"]:
            runs = []
            for seed in config["seeds"]:
                folder = OUT / "runs" / f"{family}_s{seed}_lr{lr:g}"
                run = json.loads((folder / "complete.json").read_text())
                run["metrics"] = json.loads((folder / "best_metrics.json").read_text())
                run["folder"] = str(folder.relative_to(ROOT))
                runs.append(run)
            candidates.append(
                {"lr": lr, "score": float(np.mean([r["score"] for r in runs])), "runs": runs}
            )
        selected[family] = max(candidates, key=lambda c: c["score"])
    policy = config["selection"]
    evidence = max(policy["evidence_candidates"], key=lambda f: selected[f]["score"])
    control = max(policy["conventional_candidates"], key=lambda f: selected[f]["score"])
    differences = [
        a["score"] - b["score"]
        for a, b in zip(selected[evidence]["runs"], selected[control]["runs"], strict=True)
    ]
    native = float(
        np.mean(
            [
                a["metrics"]["conditions"][c]["macro_f1"]
                - b["metrics"]["conditions"][c]["macro_f1"]
                for a, b in zip(selected[evidence]["runs"], selected[control]["runs"], strict=True)
                for c in ["C10", "C25"]
            ]
        )
    )
    result = {
        "selected": selected,
        "best_evidence": evidence,
        "best_control": control,
        "paired_primary_differences": differences,
        "native_mean_difference": native,
        "stage_b_trigger": bool(all(d > 0 for d in differences) and native >= 0),
    }
    (OUT / "selection.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "selected"}, indent=2))
    return result


if __name__ == "__main__":
    analyze()
