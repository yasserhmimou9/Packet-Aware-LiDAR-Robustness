"""Weighted scalar calibration and deterministic tied-score selective evaluation."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def fit_temperature(logits, labels, weights):
    def objective(logt):
        z = logits / np.exp(logt)
        return float(np.sum(weights * (logsumexp(z, axis=1) - z[np.arange(len(z)), labels])))

    if np.all(np.ptp(logits, axis=1) == 0):
        return 1.0, objective(0.0)

    result = minimize_scalar(
        objective, bounds=(np.log(0.05), np.log(20)), method="bounded", options={"xatol": 1e-10}
    )
    assert result.success
    return float(np.exp(result.x)), float(result.fun)


def evaluate(logits, labels, weights, present, temperature):
    p = softmax(logits, axis=1)
    pt = softmax(logits / temperature, axis=1)
    prediction = p.argmax(1)
    error = (prediction != labels).astype(float)
    sortedp = np.sort(p, axis=1)
    scores = {
        "msp": p.max(1),
        "margin": sortedp[:, -1] - sortedp[:, -2],
        "entropy": np.sum(p * np.log(np.maximum(p, 1e-30)), axis=1),
        "temperature": pt.max(1),
    }
    curves, thresholds, classes = [], [], []
    maximum = float(weights[present].sum())
    for method, confidence in scores.items():
        ids = np.flatnonzero(present)
        ids = ids[np.argsort(-confidence[ids], kind="stable")]
        cuts = (
            np.r_[np.flatnonzero(np.diff(confidence[ids]) != 0) + 1, len(ids)] if len(ids) else []
        )
        previous, aurc = 0.0, 0.0
        points = []
        cumulative_w = np.cumsum(weights[ids])
        cumulative_e = np.cumsum(weights[ids] * error[ids])
        for cut in cuts:
            coverage = float(cumulative_w[cut - 1])
            risk = float(cumulative_e[cut - 1] / coverage)
            aurc += (coverage - previous) * risk
            previous = coverage
            points.append((coverage, risk, float(confidence[ids[cut - 1]])))
        for target in [0.5, 0.7, 0.9]:
            point = next(
                (r for r in points if r[0] >= target - 1e-12),
                points[-1] if points else (0.0, 0.0, float("inf")),
            )
            accepted = present & (confidence >= point[2])
            coverage = float(weights[accepted].sum())
            risk = (
                float(np.sum(weights[accepted] * error[accepted]) / coverage) if coverage else None
            )
            thresholds.append(
                {
                    "method": method,
                    "target": target,
                    "threshold": point[2] if points else None,
                    "coverage": coverage,
                    "risk": risk,
                    "attainable": abs(coverage - target) <= 1e-12,
                    "target_met_or_exceeded": maximum >= target - 1e-12,
                }
            )
            for c in range(4):
                den = weights[labels == c].sum()
                chosen = accepted & (labels == c)
                mass = weights[chosen].sum()
                classes.append(
                    {
                        "method": method,
                        "target": target,
                        "class": c,
                        "coverage": float(mass / den) if den else None,
                        "selective_error": float(np.sum(weights[chosen] * error[chosen]) / mass)
                        if mass
                        else None,
                    }
                )
        for coverage, risk, threshold in points:
            curves.append(
                {
                    "method": method,
                    "coverage": coverage,
                    "risk": risk,
                    "threshold": threshold,
                    "aurc": aurc,
                    "partial_aurc_shared_domain": aurc,
                    "shared_domain_max": maximum,
                }
            )

    def probability_metrics(probabilities):
        confidence = probabilities.max(1)
        correct = probabilities.argmax(1) == labels
        ece = 0.0
        for b in range(15):
            chosen = (confidence >= b / 15) & (
                (confidence < (b + 1) / 15) if b < 14 else (confidence <= 1)
            )
            mass = weights[chosen].sum()
            if mass:
                ece += abs(
                    np.sum(weights[chosen] * confidence[chosen])
                    - np.sum(weights[chosen] * correct[chosen])
                )
        return {
            "nll": float(
                np.sum(
                    weights
                    * -np.log(np.maximum(probabilities[np.arange(len(labels)), labels], 1e-30))
                )
            ),
            "brier": float(
                np.sum(weights * np.sum((probabilities - np.eye(4)[labels]) ** 2, axis=1))
            ),
            "ece": float(ece),
            "empty_frequency": float(weights[~present].sum()),
        }

    return (
        [
            dict(scaling=name, **probability_metrics(prob))
            for name, prob in [("raw", p), ("temperature", pt)]
        ],
        thresholds,
        curves,
        classes,
    )
