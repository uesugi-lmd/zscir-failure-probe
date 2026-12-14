"""Train the linear failure probe on h_C and report AUROC / AUPRC (mean +- std over 5 bootstrap
probes) plus a 95% bootstrap CI over evaluation queries.

Input: two .npz files (train / eval), each with
    hC (n,d)            composed query embedding, L2-normalised
    rank (n,)           0-indexed target rank (see compute_target_ranks.py)
    gallery_size (n,)   per-query gallery size
For CIRCO (no train split) pass the CIRR train file as --train (transfer setting).

Usage: python scripts/train_eval_probe.py --train cirr_train.npz --eval cirr_val.npz
       python scripts/train_eval_probe.py --demo        # synthetic smoke test, no data needed
"""
import argparse
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from failure_probe import pole_labels, fit_probes, score, auroc_auprc, bootstrap_ci


def load(p):
    d = np.load(p)
    keep, y = pole_labels(d["rank"], d["gallery_size"])
    return d["hC"][keep], y


def demo():
    rng = np.random.default_rng(0)
    def make(n):
        h = rng.normal(size=(n, 64)); h /= np.linalg.norm(h, axis=1, keepdims=True)
        z = h[:, 0] * 8 + rng.normal(size=n)
        rank = np.where(z > 0, rng.integers(200, 2000, n), rng.integers(0, 10, n))
        return h, rank, np.full(n, 2297)
    out = {}
    for k in ("tr", "va"):
        h, r, g = make(4000); keep, y = pole_labels(r, g); out[k] = (h[keep], y)
    return out["tr"], out["va"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train"); ap.add_argument("--eval")
    ap.add_argument("--n-boot", type=int, default=5)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    (Xtr, ytr), (Xva, yva) = demo() if a.demo else (load(a.train), load(a.eval))
    print(f"train {len(ytr)} (fail {ytr.mean():.1%})  eval {len(yva)} (fail {yva.mean():.1%})")
    W, b = fit_probes(Xtr, ytr, n_boot=a.n_boot)
    S = score(Xva, W, b)
    res = np.array([auroc_auprc(yva, S[:, i]) for i in range(S.shape[1])])
    print(f"AUROC {res[:,0].mean():.3f} +- {res[:,0].std():.3f}   "
          f"AUPRC {res[:,1].mean():.3f} +- {res[:,1].std():.3f}")
    lo, hi = bootstrap_ci(yva, S.mean(1))
    print(f"95% bootstrap CI of AUROC (probe-averaged score): [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
