"""Take-equal metrics,without independence assumptions or significance testing."""

import numpy as np
from sklearn.metrics import confusion_matrix


def metrics(target, prediction, takes):
    target = np.asarray(target)
    prediction = np.asarray(prediction)
    takes = np.asarray(takes)
    unique, counts = np.unique(takes, return_counts=True)
    sizes = dict(zip(unique, counts, strict=True))
    weights = np.array([1 / sizes[t] for t in takes])
    cm = confusion_matrix(target, prediction, labels=np.arange(4), sample_weight=weights)
    true = cm.sum(1)
    pred = cm.sum(0)
    tp = cm.diagonal()
    precision = np.divide(tp, pred, out=np.zeros(4), where=pred > 0)
    recall = np.divide(tp, true, out=np.zeros(4), where=true > 0)
    f1 = np.divide(
        2 * precision * recall, precision + recall, out=np.zeros(4), where=(precision + recall) > 0
    )
    return dict(
        macro_f1=float(f1.mean()),
        balanced_accuracy=float(recall.mean()),
        precision=precision.tolist(),
        recall=recall.tolist(),
        f1=f1.tolist(),
        confusion=cm.tolist(),
        takes=len(unique),
        windows=len(target),
    )


def conditions_metrics(dataset, indexes, targets, probabilities):
    result = {}
    takes = []
    conditions = []
    for index in indexes:
        meta, _, condition = dataset.resolve(int(index))
        takes.append(meta["take"])
        conditions.append(condition)
    takes = np.array(takes)
    conditions = np.array(conditions)
    for condition in dataset.conditions:
        choose = conditions == condition
        result[condition] = metrics(
            np.asarray(targets)[choose], probabilities[choose].argmax(1), takes[choose]
        )
    return result, takes, conditions
