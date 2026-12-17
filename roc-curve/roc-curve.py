
import numpy as np

def roc_curve(y_true: list, y_score: list) -> dict:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    desc = np.argsort(y_score)[::-1]

    y_true = y_true[desc]
    y_score = y_score[desc]

    # Find the last index of each unique score group
    distinct_indices = np.where(np.diff(y_score))[0]
    threshold_indices = np.r_[distinct_indices, len(y_score) - 1]

    # Cumulative true positives and false positives
    tps = np.cumsum(y_true)[threshold_indices]
    fps = 1 + threshold_indices - tps

    # Normalize to get TPR and FPR
    tpr = np.r_[0, tps / np.sum(y_true)]
    fpr = np.r_[0, fps / np.sum(y_true == 0)]

    # Thresholds
    thresholds = np.r_[np.inf, y_score[threshold_indices]]

    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds
    }
