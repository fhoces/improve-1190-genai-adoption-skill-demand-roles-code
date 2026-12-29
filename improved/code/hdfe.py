"""Weighted least squares with two sets of fixed effects and errors clustered two ways.

Plain steps:
  1. take out both sets of fixed effects by alternating projections: subtract the weighted group means of one set,
     then of the other, until nothing moves (Frisch-Waugh-Lovell: the slopes equal those of the full dummy regression);
  2. weighted least squares of the outcome on the regressors that are left;
  3. variance clustered by A, by B and by the pair (A, B); V = V_A + V_B - V_AB (Cameron, Gelbach and Miller 2011),
     each term with its own small-sample factor G/(G-1) x (N-1)/(N-K) when the setting asks for it.
"""
import numpy as np
from scipy import stats


def codes(values):
    _, inv = np.unique(np.asarray(values).astype(str), return_inverse=True)
    return inv


def demean(M, fes, w, tol=1e-13, maxiter=5000):
    out = np.array(M, dtype=float, copy=True)
    sums_w = [np.bincount(g, weights=w) for g in fes]
    for it in range(maxiter):
        biggest = 0.0
        for g, sw in zip(fes, sums_w):
            for j in range(out.shape[1]):
                m = np.bincount(g, weights=w * out[:, j]) / sw
                out[:, j] -= m[g]
                biggest = max(biggest, float(np.abs(m).max()))
        if biggest < tol * max(1.0, float(np.abs(M).max())):
            return out, it + 1
    raise SystemExit("STOP: fixed effects not removed within the iteration limit.")


def _meat(scores, cl):
    S = np.zeros((cl.max() + 1, scores.shape[1]))
    np.add.at(S, cl, scores)
    return S.T @ S, cl.max() + 1


def fit(y, X, w, fes, clusters, names, small_sample=True):
    y = np.asarray(y, float)
    X = np.asarray(X, float).reshape(len(y), -1)
    w = np.asarray(w, float)
    fes = [codes(f) for f in fes]
    M, rounds = demean(np.column_stack([y, X]), fes, w)
    yt, Xt = M[:, 0], M[:, 1:]
    XtW = Xt.T * w
    bread = np.linalg.inv(XtW @ Xt)
    beta = bread @ (XtW @ yt)
    e = yt - Xt @ beta
    scores = Xt * (w * e)[:, None]
    N, k = Xt.shape
    K = k + sum(int(g.max()) + 1 for g in fes) - (len(fes) - 1)
    a, b = (codes(c) for c in clusters)
    ab = codes(np.char.add(np.char.add(a.astype(str), "|"), b.astype(str)))
    V = np.zeros((k, k))
    G = {}
    for sign, cl, label in ((1, a, "A"), (1, b, "B"), (-1, ab, "AB")):
        meat, g = _meat(scores, cl)
        f = g / (g - 1) * (N - 1) / (N - K) if small_sample else 1.0
        V += sign * f * (bread @ meat @ bread)
        G[label] = int(g)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    gmin = min(G["A"], G["B"])
    p = 2 * stats.t.sf(np.abs(beta / se), gmin - 1)
    ybar = np.sum(w * y) / np.sum(w)
    ssr = np.sum(w * e ** 2)
    r2 = 1 - ssr / np.sum(w * (y - ybar) ** 2)
    r2_adj = 1 - (1 - r2) * (N - 1) / (N - K)
    return {"names": list(names), "beta": beta, "se": se, "p": p, "N": int(N), "K": int(K), "clusters": G,
            "r2": float(r2), "r2_adj": float(r2_adj), "rounds": rounds}
