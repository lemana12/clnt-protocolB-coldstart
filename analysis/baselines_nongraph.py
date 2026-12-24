"""MostPop and ItemKNN on Gowalla Protocol B K=5, same split, masking and metrics as the GNN runs.

Train items are masked for val; train+val items are masked for test (mask_val_on_test=True).
ItemKNN: cosine item-item similarity on the binary train matrix, top-k neighbours per item,
score(u, i) = sum_{j in train(u)} sim(j, i). k is chosen on validation NDCG@20.
Rankings are stored in per_user/ in the same format as per_user_rankings.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from per_user_rankings import metrics_from_ranking

HERE = Path(__file__).resolve().parent
OUT = HERE / "per_user"
PDIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "gowalla" / "protocol_B" / "K5"
BASE = Path(__file__).resolve().parents[1] / "data" / "processed" / "gowalla"
PARTS = ("P1_ee", "P2_ne", "P3_en", "P4_nn")
TOPN = 50
KNN_KS = (50, 100, 200, 400, 800, 1600, 3200)


def user_dict(e):
    d = {}
    for u, i in e:
        d.setdefault(int(u), []).append(int(i))
    return {u: list(dict.fromkeys(v)) for u, v in d.items()}


def rank(score_fn, users, masks, chunk=1024):
    tops = []
    for s in range(0, len(users), chunk):
        bu = users[s : s + chunk]
        sc = score_fn(bu)
        for r, u in enumerate(bu.tolist()):
            for m in masks:
                it = m.get(u)
                if it:
                    sc[r, it] = -np.inf
        part = np.argpartition(-sc, TOPN, axis=1)[:, :TOPN]
        order = np.argsort(-np.take_along_axis(sc, part, 1), axis=1, kind="stable")
        tops.append(np.take_along_axis(part, order, 1).astype(np.int32))
    return np.concatenate(tops)


def knn_sim(X: sp.csr_matrix, k: int) -> sp.csr_matrix:
    Xc = X.tocsc().astype(np.float32)
    norms = np.sqrt(np.asarray(Xc.multiply(Xc).sum(0)).ravel())
    norms[norms == 0] = 1.0
    Xn = Xc @ sp.diags(1.0 / norms)
    S = (Xn.T @ Xn).tocsr()
    S.setdiag(0)
    S.eliminate_zeros()
    rows, cols, vals = [], [], []
    for i in range(S.shape[0]):
        a, b = S.indptr[i], S.indptr[i + 1]
        if b == a:
            continue
        c, v = S.indices[a:b], S.data[a:b]
        if len(v) > k:
            keep = np.argpartition(-v, k)[:k]
            c, v = c[keep], v[keep]
        rows.append(np.full(len(c), i)); cols.append(c); vals.append(v)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=S.shape)


def main() -> None:
    stats = json.loads((BASE / "stats.json").read_text(encoding="utf-8"))
    n_u, n_i = int(stats["n_users"]), int(stats["n_items"])
    train = np.load(PDIR / "train.npy")
    val = np.load(BASE / "val.npy")
    test = np.load(BASE / "test.npy")
    tr_d, va_d, te_d = user_dict(train), user_dict(val), user_dict(test)
    va_users = np.array(sorted(va_d), dtype=np.int64)
    te_users = np.array(sorted(te_d), dtype=np.int64)
    gts = {"overall": te_d, **{p: user_dict(np.load(PDIR / f"test_{p}.npy")) for p in PARTS}}
    X = sp.csr_matrix((np.ones(len(train), np.float32), (train[:, 0], train[:, 1])), shape=(n_u, n_i))
    X.data[:] = 1.0

    results = {}
    pop = np.bincount(train[:, 1], minlength=n_i).astype(np.float64)
    pop_fn = lambda bu: np.tile(pop, (len(bu), 1))
    top = rank(pop_fn, te_users, [tr_d, va_d])
    np.savez_compressed(OUT / "mostpop_gowalla_B5.npz", users=te_users, top50=top)
    results["MostPop"] = {p: metrics_from_ranking(top, te_users, g) for p, g in gts.items()}
    print("MostPop", {p: round(results["MostPop"][p]["recall@20"], 5) for p in gts}, flush=True)

    val_scores = {}
    best = None
    for k in KNN_KS:
        S = knn_sim(X, k)
        fn = lambda bu, S=S: np.asarray((X[bu] @ S).todense())
        vt = rank(fn, va_users, [tr_d])
        v = metrics_from_ranking(vt, va_users, va_d)["ndcg@20"]
        val_scores[k] = v
        print(f"ItemKNN k={k} val ndcg@20={v:.5f}", flush=True)
        if best is None or v > best[1]:
            best = (k, v, S)
    k, _, S = best
    fn = lambda bu: np.asarray((X[bu] @ S).todense())
    top = rank(fn, te_users, [tr_d, va_d])
    np.savez_compressed(OUT / "itemknn_gowalla_B5.npz", users=te_users, top50=top)
    results["ItemKNN"] = {p: metrics_from_ranking(top, te_users, g) for p, g in gts.items()}
    results["ItemKNN_selection"] = {"val_ndcg@20_by_k": val_scores, "chosen_k": k}
    print("ItemKNN", k, {p: round(results["ItemKNN"][p]["recall@20"], 5) for p in gts}, flush=True)
    (HERE / "baselines_nongraph_gowalla_B5.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
