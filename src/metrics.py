"""
metrics.py -- evaluation metrics, in NumPy only

The validation and test notebooks (src/results/) compute every metric they report with these
functions. Besides accuracy they give per-class precision and recall, macro-F1 and the
confusion matrix, which reveal a model that neglects one class even when accuracy looks good.
"""

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes):
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        cm[int(t), int(p)] += 1
    return cm


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def per_class(cm):
    """Precision, recall and F1 of each class (one class against the other two)."""
    out = []
    for k in range(cm.shape[0]):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append({"precision": float(prec), "recall": float(rec), "f1": float(f1),
                    "support": int(cm[k, :].sum())})
    return out


def macro_f1(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, n_classes)
    return float(np.mean([c["f1"] for c in per_class(cm)]))


def summary(y_true, y_pred, n_classes, class_names=None):
    """Every number the report needs, in one dict."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    pc = per_class(cm)
    names = class_names or [str(i) for i in range(n_classes)]
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": float(np.mean([c["f1"] for c in pc])),
        "balanced_acc": float(np.mean([c["recall"] for c in pc])),
        "confusion_matrix": cm.tolist(),
        "per_class": {names[i]: pc[i] for i in range(n_classes)},
    }


def pretty(s, class_names=None):
    """A plain-text summary."""
    lines = [f"accuracy      {s['accuracy']:.4f}",
             f"macro-F1      {s['macro_f1']:.4f}",
             f"balanced acc  {s['balanced_acc']:.4f}",
             "",
             "confusion matrix (rows = true, columns = predicted):"]
    cm = np.array(s["confusion_matrix"])
    names = class_names or [str(i) for i in range(len(cm))]
    w = max(len(n) for n in names) + 2
    lines.append(" " * w + "".join(f"{n:>{w}}" for n in names))
    for i, row in enumerate(cm):
        lines.append(f"{names[i]:>{w}}" + "".join(f"{v:>{w}}" for v in row))
    return "\n".join(lines)
