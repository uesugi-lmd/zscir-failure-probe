"""Linear failure probe: logistic regression on h_C, trained with AdamW.

Several probes are trained at once, one per bootstrap resample of the training queries.
"""
import numpy as np
import torch
import torch.nn as nn

LR, WEIGHT_DECAY, EPOCHS = 1e-2, 1e-2, 400      # full-batch, zero-initialised, BCE
BOOT_SEED = 12345


def fit_probes(X, y, n_boot=5, device=None, boot_seed=BOOT_SEED):
    """X: (n, d) float array (h_C of kept training queries), y: (n,) in {0,1}.
    Returns W (n_boot, d), b (n_boot, 1)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n = len(y)
    gen = np.random.default_rng(boot_seed)
    boot = torch.tensor(np.stack([gen.choice(n, n, replace=True) for _ in range(n_boot)]),
                        dtype=torch.long, device=device)
    Xt = torch.tensor(X, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.float32, device=device)
    Xb, yb = Xt[boot], yt[boot]
    W = torch.zeros(n_boot, X.shape[1], device=device, requires_grad=True)
    b = torch.zeros(n_boot, 1, device=device, requires_grad=True)
    opt = torch.optim.AdamW([W, b], lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        pred = torch.baddbmm(b.unsqueeze(-1), Xb, W.unsqueeze(-1)).squeeze(-1)
        loss_fn(pred, yb).backward()
        opt.step()
    return W.detach(), b.detach()


def score(X, W, b):
    """Raw logits, shape (n, n_boot). AUROC is computed on logits (monotone in probability)."""
    Xt = torch.tensor(X, dtype=torch.float32, device=W.device)
    with torch.no_grad():
        return (Xt @ W.T + b.T).cpu().numpy()
