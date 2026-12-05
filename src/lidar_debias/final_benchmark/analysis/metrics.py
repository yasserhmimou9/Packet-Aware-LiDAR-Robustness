"""Post-inference exact tied-group metrics with operational frozen thresholds."""

import numpy as np
from scipy.special import softmax


def confidence_scores(logits, temperature):
    probabilities = softmax(logits, axis=1)
    ordered = np.sort(probabilities, axis=1)
    return probabilities, {
        "msp": probabilities.max(1),
        "margin": ordered[:, -1] - ordered[:, -2],
        "entropy": np.sum(probabilities * np.log(np.maximum(probabilities, 1e-30)), axis=1),
        "temperature": softmax(logits / temperature, axis=1).max(1),
    }


def probability_metrics(logits, labels, weights):
    p = softmax(logits, axis=1)
    confidence = p.max(1)
    correct = p.argmax(1) == labels
    ece = 0.0
    for b in range(15):
        chosen = (confidence >= b / 15) & (
            (confidence < (b + 1) / 15) if b < 14 else (confidence <= 1)
        )
        ece += abs(np.sum(weights[chosen] * (confidence[chosen] - correct[chosen])))
    return {
        "nll": float(np.sum(weights * -np.log(np.maximum(p[np.arange(len(p)), labels], 1e-30)))),
        "brier": float(np.sum(weights * np.sum((p - np.eye(4)[labels]) ** 2, axis=1))),
        "ece": float(ece),
    }


def curve(score, error, weights, available, shared_max):
    ids = np.flatnonzero(available)
    ids = ids[np.argsort(-score[ids], kind="stable")]
    if not len(ids):
        return (
            {
                "aurc": 0.0,
                "partial_aurc": 0.0,
                "maximum_coverage": 0.0,
                "shared_domain_max": shared_max,
            },
            [],
            [],
        )
    cuts = np.r_[np.flatnonzero(np.diff(score[ids]) != 0) + 1, len(ids)]
    mass = np.cumsum(weights[ids])[cuts - 1]
    risk = np.cumsum(weights[ids] * error[ids])[cuts - 1] / mass
    before = np.r_[0.0, mass[:-1]]
    aurc = np.sum((mass - before) * risk)
    partial = np.sum(
        np.maximum(0, np.minimum(mass, shared_max) - np.minimum(before, shared_max)) * risk
    )
    return (
        {
            "aurc": float(aurc),
            "partial_aurc": float(partial),
            "maximum_coverage": float(mass[-1]),
            "shared_domain_max": float(shared_max),
        },
        mass,
        risk,
    )


def frozen_threshold(score, error, weights, available, threshold, labels):
    accepted = (
        available & (score >= threshold) if threshold is not None else np.zeros(len(score), bool)
    )
    mass = weights[accepted].sum()
    result = {
        "coverage": float(mass),
        "risk": float(np.sum(weights[accepted] * error[accepted]) / mass) if mass else None,
    }
    per_class = []
    for c in range(4):
        chosen = accepted & (labels == c)
        den = weights[labels == c].sum()
        num = weights[chosen].sum()
        per_class.append(
            {
                "class": c,
                "coverage": float(num / den) if den else None,
                "selective_error": float(np.sum(weights[chosen] * error[chosen]) / num)
                if num
                else None,
            }
        )
    assert not accepted[~available].any()
    return result, per_class
