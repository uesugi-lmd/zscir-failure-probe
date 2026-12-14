import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def auroc_auprc(y, s):
    return roc_auc_score(y, s), average_precision_score(y, s)


def bootstrap_ci(y, s, n=1000, seed=0, level=0.95):
    """Percentile bootstrap CI of AUROC over evaluation queries."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return lo, hi
