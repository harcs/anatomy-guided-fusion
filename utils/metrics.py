import numpy as np
from sklearn.metrics import precision_recall_fscore_support, average_precision_score, roc_auc_score

# ================
# CLASSIFICATION METRICS
# ================
def _compute_scores(labels, probabilities, score_fn, require_both_classes):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    scores = []
    for i in range(labels.shape[1]):
        target = labels[:, i]
        if not len(target) or (require_both_classes and len(np.unique(target)) < 2) or not target.any():
            scores.append(float("nan"))
        else:
            scores.append(float(score_fn(target, probabilities[:, i])))
    valid = [score for score in scores if np.isfinite(score)]
    return (float(np.mean(valid)) if valid else float("nan")), scores


def compute_aurocs(labels, probabilities):
    return _compute_scores(labels, probabilities, roc_auc_score, True)

def compute_auprcs(labels, probabilities):
    return _compute_scores(labels, probabilities, average_precision_score, False)

def compute_classification_metrics(labels, probabilities):
    # Thresholded predictions give precision/recall/F1; ranking metrics use probabilities
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    predictions = probabilities >= 0.5
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average=None, zero_division=0
    )
    auroc, per_class_auroc = compute_aurocs(labels, probabilities)
    auprc, per_class_auprc = compute_auprcs(labels, probabilities)
    per_class_metrics = [
        {"precision": float(p), "recall": float(r), "f1": float(f),
         "auroc": a, "auprc": ap}
        for p, r, f, a, ap in zip(precision, recall, f1, per_class_auroc, per_class_auprc)
    ]
    return (float(precision.mean()), float(recall.mean()), float(f1.mean()), auroc, auprc, per_class_metrics)
