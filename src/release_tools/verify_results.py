"""Level 2: independent verification of approved aggregates, never observation loading."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 2e-12


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_manifest(root):
    root = Path(root).resolve()
    count = 0
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
            raise ValueError("Manifest mismatch: " + relative)
        count += 1
    return count


def verify(results):
    results = Path(results)
    count = verify_manifest(results)
    d = pd.read_csv(
        results / "tables/CONFUSION_MATRICES.csv",
        dtype={"model_seed": str},
        float_precision="round_trip",
    )
    d = d[(d.model == "P1") & (d.mechanism == "burst") & (d.rate == 0.5)]
    scores = []
    for (model_seed, corruption_seed, arm), rows in d.groupby(
        ["model_seed", "corruption_seed", "arm"]
    ):
        matrix = rows.pivot(
            index="true_class", columns="predicted_class", values="take_equal_count"
        ).reindex(index=range(4), columns=range(4))
        m = matrix.to_numpy()
        assert m.shape == (4, 4) and np.isfinite(m).all() and np.all(m >= 0)
        assert abs(m.sum() - 32) < TOLERANCE
        denominator = m.sum(0) + m.sum(1)
        score = np.divide(
            2 * np.diag(m), denominator, out=np.zeros(4), where=denominator > 0
        ).mean()
        scores.append(
            dict(model_seed=model_seed, corruption_seed=corruption_seed, arm=arm, macro_f1=score)
        )
    pairs = (
        pd.DataFrame(scores)
        .pivot(index=["model_seed", "corruption_seed"], columns="arm", values="macro_f1")
        .sort_index()
    )
    assert pairs.shape == (15, 3)
    expected_pairs = pd.read_csv(
        results / "primary/PRIMARY_RECOMPUTED_PAIRS.csv",
        dtype={"model_seed": str},
        float_precision="round_trip",
    )
    expected_pairs = expected_pairs.set_index(["model_seed", "corruption_seed"]).sort_index()
    for arm in "ABC":
        np.testing.assert_allclose(pairs[arm], expected_pairs[arm], rtol=0, atol=TOLERANCE)
    for first, second in [("A", "C"), ("A", "B"), ("C", "B")]:
        column = first + "_minus_" + second
        pairs[column] = pairs[first] - pairs[second]
        np.testing.assert_allclose(pairs[column], expected_pairs[column], rtol=0, atol=TOLERANCE)
    gates = json.loads((results / "manifests/SCIENTIFIC_GATES.json").read_text())
    means = {arm: float(pairs[arm].mean()) for arm in "ABC"}
    means.update({key: float(pairs[key].mean()) for key in ["A_minus_C", "A_minus_B", "C_minus_B"]})
    for key, value in means.items():
        assert abs(value - gates["primary"][key]) < TOLERANCE
    assert int((pairs.A_minus_C > 0).sum()) == 15
    expected_counts = {
        "takes": 32,
        "masks": 960,
        "cases": 2912,
        "model_instances": 25,
        "model_families": 9,
        "evaluations": 72800,
    }
    assert gates["counts"] == expected_counts
    recognition = pd.read_csv(results / "tables/FINAL_RECOGNITION_RESULTS.csv")
    assert recognition.model.nunique() == 9 and len(recognition) == 2275
    assert recognition.condition.nunique() == 91
    assert recognition[["model", "model_seed"]].drop_duplicates().shape[0] == 25
    assert (recognition.takes == 32).all()
    assert len(recognition) * 32 == 72800
    # The only clean condition is counted once per frozen instance.
    assert len(recognition[recognition.mechanism == "clean"]) == 25
    budgets = pd.read_csv(results / "tables/REALIZED_LOSS_BUDGETS.csv")
    assert budgets.ab_budget_equal.all() and budgets.bc_identical_mask.all()
    return {
        "passed": True,
        "primary": means,
        "positive_pairs": 15,
        "counts": expected_counts,
        "verified_hashes": count,
        "tolerance_absolute": TOLERANCE,
        "scope": "archived take-equal aggregate confusion; descriptive seed pairs, not people",
    }, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    status, pairs = verify(args.results)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(args.output / "recomputed_pairs.csv")
        (args.output / "verification.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status))


if __name__ == "__main__":
    main()
