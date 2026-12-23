"""Метрики бинарной классификации (положительный класс — Parasitized)."""
import numpy as np
from sklearn.metrics import roc_auc_score


def binary_metrics(y_true, p_parasitized, threshold=0.5):
    """y_true: 0 = Parasitized, 1 = Uninfected (как индексы CLASSES).
    p_parasitized: вероятность заражения из Softmax."""
    pos = np.asarray(y_true) == 0
    pred = np.asarray(p_parasitized) >= threshold
    tp = int((pred & pos).sum()); fn = int((~pred & pos).sum())
    fp = int((pred & ~pos).sum()); tn = int((~pred & ~pos).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": threshold,
        "Accuracy": (tp + tn) / len(pos) * 100,
        "Precision": prec * 100,
        "Recall": rec * 100,
        "Specificity": tn / (tn + fp) * 100 if tn + fp else 0.0,
        "F1": 2 * prec * rec / (prec + rec) * 100 if prec + rec else 0.0,
        "AUC": roc_auc_score(pos, p_parasitized) * 100,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }


def threshold_for_recall(y_true, p_parasitized, target=0.95):
    """Наибольший порог, при котором чувствительность на ВАЛИДАЦИИ не ниже target.
    Порог подбирается только на валидационной выборке, тест для этого не используется."""
    pos = np.asarray(y_true) == 0
    for t in np.round(np.arange(0.50, 0.0, -0.01), 2):
        if (np.asarray(p_parasitized)[pos] >= t).mean() >= target:
            return float(t)
    return 0.01
