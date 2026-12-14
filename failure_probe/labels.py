"""Failure labels (paper Sec. 3.2).

Input ranks are the 0-INDEXED target rank (best = 0), as produced by
scripts/compute_target_ranks.py. They are converted to the paper's 1-indexed convention
(r = rank + 1) before applying the cutoffs, so that
    success : r <= 10          (i.e. target in the top 10, matching R@10)
    failure : r >  alpha*|G|   (alpha = 0.01)
"""
import numpy as np

SUCCESS_RANK = 10        # 1-indexed
FAIL_FRACTION = 0.01


def pole_labels(rank0, gallery_size, alpha=FAIL_FRACTION, success=SUCCESS_RANK):
    """Return (mask, y). Intermediate queries are dropped. y: 1 = failure, 0 = success.
    gallery_size may be per query (needed for Fashion-IQ)."""
    r = np.asarray(rank0) + 1
    tau = np.asarray(gallery_size) * alpha
    keep = (r <= success) | (r > tau)
    return keep, (r[keep] > (tau if tau.ndim == 0 else tau[keep])).astype(int)
