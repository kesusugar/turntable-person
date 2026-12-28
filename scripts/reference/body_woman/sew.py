"""cutting and hemming of meshes, from man_body/garments.py"""
import numpy as np; from scipy.sparse import coo_matrix
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def adj(T, n): e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); L = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); L.data[:] = 1; return L, np.asarray(L.sum(1)).ravel()[:, None] + 1e-9
def clip(P, T, f):
    """the part where f > 0, cut clean through the triangles"""
    k = f > 0; c = k[T].sum(1); out = [T[c == 3]]; Q = [P]; n = len(P); new = {}
    def cut(i, j):
        key = (min(i, j), max(i, j))
        if key not in new: a = f[i] / (f[i] - f[j]); new[key] = n + len(new); Q.append((P[i] + (P[j] - P[i]) * a)[None])
        return new[key]
    ex = []
    for t in T[(c == 1) | (c == 2)]:
        s = k[t]
        if s.sum() == 1: r = int(np.flatnonzero(s)[0]); a, b_, d = t[r], t[(r + 1) % 3], t[(r + 2) % 3]; ex.append([a, cut(a, b_), cut(a, d)])
        else: r = int(np.flatnonzero(~s)[0]); a, b_, d = t[r], t[(r + 1) % 3], t[(r + 2) % 3]; u, v = cut(a, b_), cut(a, d); ex += [[u, b_, d], [u, d, v]]
    T = np.concatenate(out + ([np.array(ex)] if ex else [])).astype(np.int64); P = np.concatenate(Q); u = np.unique(T); re = np.full(len(P), -1); re[u] = np.arange(len(u)); return P[u], re[T]
def biggest(P, T, n=1):
    from scipy.sparse.csgraph import connected_components; m = len(P); _, l = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (m, m)), directed=False); c = np.bincount(l[T[:, 0]]); q = np.isin(l[T[:, 0]], np.argsort(-c)[:n]); T = T[q]; u = np.unique(T); re = np.full(m, -1); re[u] = np.arange(len(u)); return P[u], re[T]
def loops(T):
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); s = {(a, b) for a, b in e.tolist()}; nx = {a: b for a, b in s if (b, a) not in s}; o = []
    while nx:
        a = next(iter(nx)); l = [a]
        while nx.get(l[-1]) is not None: l.append(nx.pop(l[-1]))
        if len(l) > 12: o.append(np.array(l[:-1] if l[0] == l[-1] else l))
    return o
def smoothloop(P, l, k=6):
    q = P[l].copy()
    for _ in range(k): q = q * .5 + (np.roll(q, 1, 0) + np.roll(q, -1, 0)) * .25
    P[l] = q
def flange(P, T, l, steps):
    """a border turned in: steps = [(vector, share towards the loop's middle in mm)]; the inside of a hem"""
    P, T, prev, c = P, T, l, P[l].mean(0); base = P[l]
    for vec, sh in steps:
        ax = unit(np.asarray(vec, float)) if np.linalg.norm(vec) > 0 else np.zeros(3); r = base - c; r = r - (r @ ax)[:, None] * ax; q = base + vec - unit(r) * sh; i = np.arange(len(P), len(P) + len(l)); P = np.r_[P, q]; a, b_ = prev, np.roll(prev, -1); d, e = i, np.roll(i, -1); T = np.r_[T, np.stack([b_, a, d], 1), np.stack([b_, d, e], 1)]; prev = i
    return P, T
