"""Marker-search engines. Every engine receives the same anchor calls and no query map."""
import sys
from pathlib import Path

import numpy as np

VENDOR = Path(__file__).resolve().parents[1] / "src/layer1"
sys.path.insert(0, str(VENDOR))
import recovery_baselines as recovery_baselines as recovery_baselines as recovery


def independent_check(left, right, i, j, reverse):
    joint, same, opposite = recovery.agreements(left, right, i, j)
    keep = (joint >= max(10, int(np.ceil(.75*len(left))))) & (np.where(reverse, opposite, same) >= .985*joint)
    return i[keep], j[keep], reverse[keep]


def embedding(calls):
    # One-hot called dosages, centroid of the three vertices for missingness.
    values = np.stack([calls.T == k for k in range(3)], axis=2).astype(np.float32)
    values[calls.T < 0] = 1/3
    return np.ascontiguousarray(values.reshape(calls.shape[1], -1))


def graph_candidates(left, right):
    import faiss
    faiss.omp_set_num_threads(1)
    index = faiss.IndexHNSWFlat(3*len(left), 16)
    index.hnsw.efConstruction = 80
    index.hnsw.efSearch = 64
    index.add(embedding(left))
    blocks = []
    k = min(32, left.shape[1])
    for trial in [right, np.where(right < 0, -1, 2-right)]:
        _, idx = index.search(embedding(trial), k)
        j = np.broadcast_to(np.arange(right.shape[1])[:, None], idx.shape)
        ok = idx >= 0
        blocks.append(idx[ok].astype(np.int64)*right.shape[1] + j[ok])
    keys = np.unique(np.concatenate(blocks))
    return np.column_stack(np.divmod(keys, right.shape[1]))


def recover(fit_a, fit_b, val_a, val_b, method, seed=7291):
    if method in {"packed", "unpruned"}:
        from packed_match import packed_search
        i, j, reverse, candidates = packed_search(fit_a, fit_b, prune=method=="packed")
    elif method == "hnsw":
        pairs = graph_candidates(fit_a, fit_b)
        candidates = len(pairs)
        # Bound peak memory of exact rescoring when many neighbours are returned.
        blocks = [recovery.keep_concordant(fit_a, fit_b, pairs[k:k+32768])
                  for k in range(0, candidates, 32768)]
        i, j, reverse, score = [np.concatenate(part) for part in zip(*blocks)]
        ok = recovery.dual_unique(i, j, score, fit_a.shape[1], fit_b.shape[1])
        i, j, reverse = i[ok], j[ok], reverse[ok]
    elif method in {"multi", "dense"}:
        # Constant categories remove the right allele-category side channel.
        return recovery.recover(fit_a, fit_b, val_a, val_b, np.ones(fit_a.shape[1], dtype=int),
                                np.ones(fit_b.shape[1], dtype=int),
                                "multiple_fingerprints" if method == "multi" else "exhaustive",
                                np.random.default_rng(seed))
    else:
        raise ValueError(f"Unknown method {method}")
    return (*independent_check(val_a, val_b, i, j, reverse), int(candidates))
