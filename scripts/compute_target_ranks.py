"""Target rank of each query (0-indexed), cosine similarity, stable sort, reference excluded.

Input .npz:  queries (Q,d) composed embeddings, gallery (G,d), gallery_ids (G,), targets (Q,)
             (id of the target image), ref_ids (Q,) (id of the reference image, or "" if none).
Output .npz: rank (Q,), gallery_size (Q,)
Usage: python scripts/compute_target_ranks.py in.npz out.npz
"""
import sys
import numpy as np


def target_ranks(q, g, gids, targets, ref_ids):
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
    g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
    pos = {k: i for i, k in enumerate(gids)}
    ranks = np.empty(len(q), dtype=np.int64)
    for i in range(len(q)):
        sim = g @ q[i]
        if ref_ids[i] in pos:
            sim[pos[ref_ids[i]]] = -np.inf          # official reference-exclusion rule
        order = np.argsort(-sim, kind="stable")      # stable: ties keep gallery order
        ranks[i] = int(np.where(order == pos[targets[i]])[0][0])
    return ranks


if __name__ == "__main__":
    d = np.load(sys.argv[1], allow_pickle=True)
    r = target_ranks(d["queries"], d["gallery"], list(d["gallery_ids"]),
                     list(d["targets"]), list(d["ref_ids"]))
    np.savez(sys.argv[2], rank=r, gallery_size=np.full(len(r), len(d["gallery"])))
