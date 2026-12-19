import numpy as np


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    rs = [
        len(set(np.where(y_true[i] > 0)[0]) & set(np.argsort(y_score[i])[-k:]))
        / len(np.where(y_true[i] > 0)[0])
        for i in range(len(y_true))
        if np.any(y_true[i] > 0)
    ]
    return float(np.mean(rs) * 100.0) if rs else 0.0


def f1_multilabel(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    num_classes = y_true.shape[1]
    supports = [int(np.sum(y_true[:, c] == 1)) for c in range(num_classes)]
    total_support = sum(supports)
    if total_support == 0:
        return 0.0
    f1s = [
        (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        for c in range(num_classes)
        for tp in [int(np.sum((y_true[:, c] == 1) & (y_pred[:, c] == 1)))]
        for fp in [int(np.sum((y_true[:, c] == 0) & (y_pred[:, c] == 1)))]
        for fn in [int(np.sum((y_true[:, c] == 1) & (y_pred[:, c] == 0)))]
    ]
    return float(sum(f * s for f, s in zip(f1s, supports)) / total_support * 100.0)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = y_true.ravel().astype(int)
    ys = y_score.ravel().astype(float)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0

    order = np.argsort(ys, kind="mergesort")
    ys_sorted = ys[order]
    yt_sorted = yt[order]

    ranks = np.zeros(len(ys_sorted), dtype=float)
    i = 0
    n = len(ys_sorted)
    while i < n:
        j = i
        while j + 1 < n and ys_sorted[j + 1] == ys_sorted[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1

    pos_rank_sum = sum(ranks[idx] for idx in range(n) if yt_sorted[idx] == 1)
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc * 100.0)


def f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.ravel().astype(int)
    yp = y_pred.ravel().astype(int)
    supports = [int(np.sum(yt == c)) for c in (0, 1)]
    total = sum(supports)
    if total == 0:
        return 0.0
    f1s = [
        (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        for c in (0, 1)
        for tp in [int(np.sum((yt == c) & (yp == c)))]
        for fp in [int(np.sum((yt != c) & (yp == c)))]
        for fn in [int(np.sum((yt == c) & (yp != c)))]
    ]
    return float(sum(f * s for f, s in zip(f1s, supports)) / total * 100.0)


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.ravel().astype(int)
    yp = y_pred.ravel().astype(int)
    precs = [
        tp / (tp + fp) if (tp + fp) > 0 else 0.0
        for c in (0, 1)
        for tp in [int(np.sum((yt == c) & (yp == c)))]
        for fp in [int(np.sum((yt != c) & (yp == c)))]
    ]
    return float(np.mean(precs) * 100.0)


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.ravel().astype(int)
    yp = y_pred.ravel().astype(int)
    recs = [
        tp / (tp + fn) if (tp + fn) > 0 else 0.0
        for c in (0, 1)
        for tp in [int(np.sum((yt == c) & (yp == c)))]
        for fn in [int(np.sum((yt == c) & (yp != c)))]
    ]
    return float(np.mean(recs) * 100.0)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, task: str = "diagnosis") -> dict:
    if task == "heart_failure":
        yt = y_true.ravel().astype(int)
        yp = (y_score.ravel() >= 0.5).astype(int)
        return {
            "AUC": round(roc_auc(yt, y_score), 2),
            "F1":  round(f1_binary(yt, yp), 2),
            "P":   round(precision(yt, yp), 2),
            "R":   round(recall(yt, yp), 2),
        }

    yp = (y_score >= 0.5).astype(int)
    if yp.sum() == 0:
        for i in range(len(y_score)):
            yp[i, int(np.argmax(y_score[i]))] = 1
    return {
        "R@10": round(recall_at_k(y_true, y_score, 10), 2),
        "R@20": round(recall_at_k(y_true, y_score, 20), 2),
        "F1":   round(f1_multilabel(y_true, yp), 2),
    }
