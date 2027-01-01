import numpy as np
import pandas as pd


def evaluate_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    # ROC-AUC via trapezoidal rule (no compiled sklearn binary needed)
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    pos = max(int((y_true == 1).sum()), 1)
    neg = max(int((y_true == 0).sum()), 1)
    tpr = np.r_[0.0, np.cumsum(y_sorted == 1) / pos, 1.0]
    fpr = np.r_[0.0, np.cumsum(y_sorted == 0) / neg, 1.0]
    auc = float(np.trapezoid(tpr, fpr))

    return pd.DataFrame([{"precision": precision, "recall": recall, "auc": auc}])


if __name__ == "__main__":
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_prob = [0.9, 0.2, 0.7, 0.4, 0.6, 0.1, 0.8, 0.3]
    print(evaluate_metrics(y_true, y_prob).to_string(index=False))