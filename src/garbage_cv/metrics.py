import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report

__all__ = ["summarize", "confusion_weights"]
def summarize(truth, prediction, classes):
    labels = list(range(len(classes)))
    return {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(f1_score(truth, prediction, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(truth, prediction, labels=labels).tolist(),
        "per_class": classification_report(truth, prediction, labels=labels,
                                           target_names=classes, output_dict=True, zero_division=0),
    }

def confusion_weights(matrix, top_k=2, strength=0.5):
    """Upweight classes in the top validation confusion pairs; never inspect test."""
    matrix = np.asarray(matrix, dtype=float)
    n = len(matrix)
    if matrix.shape != (n, n) or np.any(matrix < 0):
        raise ValueError("Expected nonnegative square confusion matrix")
    support = matrix.sum(axis=1)
    rates = np.divide(matrix, support[:, None], out=np.zeros_like(matrix),
                      where=support[:, None] != 0)
    pairs = sorted([(float(rates[i, j] + rates[j, i]), i, j)
                    for i in range(n) for j in range(i+1, n)], reverse=True)
    weights = np.ones(n)
    chosen = []
    for score, i, j in pairs[:top_k]:
        if score > 0:
            weights[i] += strength
            weights[j] += strength
            chosen.append({"classes": [i, j], "bidirectional_error": score})
    return weights.tolist(), chosen