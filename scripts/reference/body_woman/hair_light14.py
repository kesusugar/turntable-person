"""python hair_light.py : best/hair13's cards for the game -> head/hair.npz (near), head/hair_far.npz, head/hair.png
long cards lose their middle column (their waves need every row), the innermost ones go; the vertex colour's profile down the strand goes into the picture, only what differs from card to card stays at the points (COLOR_0)"""
import numpy as np, cv2; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc; from scipy.ndimage import gaussian_filter1d as g1
B = '../gnm14/'; h = np.load(B + 'hair_game.npz'); P, N, uv, C, T, J, W = (h[k] for k in ('P', 'N', 'uv', 'C', 'T', 'J', 'W')); im = cv2.imread(B + 'hair.png', -1).astype(np.float32); n = len(P); _, l = cc(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), directed=False); cnt = np.bincount(l)
v = uv[:, 1]; b = np.linspace(0, v.max() + 1e-6, 41); k = np.digitize(v, b) - 1; lg = np.isin(cnt[l], (51, 45, 72, 39, 20, 24, 26, 28, 30, 44)); pr = np.array([[np.median(C[lg & (k == q), c]) if (lg & (k == q)).any() else np.nan for c in range(3)] for q in range(40)]); ok = np.isfinite(pr[:, 0]); pr = np.stack([g1(np.interp(np.arange(40), np.flatnonzero(ok), pr[ok, c]), 1.5) for c in range(3)], 1); bc = (b[1:] + b[:-1]) / 2; pf = lambda y: np.stack([np.interp(y, bc, pr[:, c]) for c in range(3)], -1); R = C / pf(v); TOP = 1.45; print('profile', pr[::8].round(2).tolist(), 'rest', np.percentile(R, [1, 10, 50, 90, 99], 0).round(2).tolist()); R = np.clip(np.maximum(R, .85) / TOP, 0, 1)
y = (np.arange(im.shape[0]) + .5) / im.shape[0]; a = im[..., 3:]; col = (np.maximum(im[..., :3], 0) / 255)**2.2 * (pf(y)[:, None, ::-1] * TOP); print('clipped', ((col > 1).any(2) & (a[..., 0] > 60)).mean().round(4)); np.save('h14/hair_col.npy', np.dstack([np.clip(col, 0, 1), a / 255]).astype(np.float16))
def build(keepcol, rowstep, drop):
    Tn, used = [], np.zeros(n, bool); xz = np.hypot(P[:, 0], P[:, 2] + .01); order = []
    for q in np.flatnonzero(cnt == 51): i = np.flatnonzero(l == q); w = P[i][:, 1] < 1.58; order.append((np.median((xz[i] - np.interp(P[i, 1], [1.33, 1.45, 1.6], [.10, .10, .095]))[w]) if w.any() else 9, q))
    out = {q for _, q in sorted(order)[:drop]}
    for q in range(len(cnt)):
        i = np.flatnonzero(l == q); t = T[l[T[:, 0]] == q]
        if q in out: continue
        if cnt[q] in (51, 45, 24, 39, 72):
            g = i.reshape(-1, 3); rr = np.arange(0, len(g), rowstep); rr = np.r_[rr, len(g) - 1] if rr[-1] != len(g) - 1 else rr; g = g[rr][:, [0, 2]]; f = np.array([e for r in range(len(g) - 1) for e in ([g[r, 0], g[r + 1, 0], g[r + 1, 1]], [g[r, 0], g[r + 1, 1], g[r, 1]])]); s = (np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]) * N[f].sum(1)).sum(1) < 0; f[s] = f[s][:, ::-1]; Tn.append(f)
        else: Tn.append(t)
    t = np.concatenate(Tn); u = np.unique(t); re = np.full(n, -1); re[u] = np.arange(len(u)); return dict(P=P[u], N=N[u], uv=uv[u], C=R[u].astype(np.float32), T=re[t], J=J[u], W=W[u])
g3 = [int(q) for q in np.flatnonzero(cnt == 51)[:1]]; i = np.flatnonzero(l == g3[0]); print('card grid check, spread of a row mm', (np.ptp(uv[i].reshape(-1, 3, 2)[..., 1], 1).max()).round(4))
import subprocess, os; from scipy.spatial import cKDTree
A = build(True, 1, 0)
def slim(c_, tris):          # the head's own sheets (dark base, cap) with fewer triangles
    t = T[l[T[:, 0]] == np.flatnonzero(cnt == c_)[0]]; u = np.unique(t); re = np.full(n, -1); re[u] = np.arange(len(u)); np.savez('h14/_s.npz', P=P[u], N=N[u], uv=uv[u], T=re[t]); subprocess.run([os.environ['BLENDER'], '-b', '--factory-startup', '--python', 'thin.py', '--', 'h14/_s.npz', 'h14/_s2.npz', str(tris)], capture_output=True); q = np.load('h14/_s2.npz'); k = cKDTree(P[u]).query(q['P'])[1]; return dict(P=q['P'], N=q['N'], uv=q['uv'], C=R[u][k].astype(np.float32), J=J[u][k], W=W[u][k], T=q['T'])
isb = np.isin(cnt[l], (781, 1162)); ku = cKDTree(np.c_[P, uv]).query(np.c_[A['P'], A['uv']])[1]; keep = ~isb[ku]; t_ = A['T'][keep[A['T']].all(1)]; u_ = np.unique(t_); re_ = np.full(len(A['P']), -1); re_[u_] = np.arange(len(u_)); ps = [dict({k: A[k][u_] for k in ('P', 'N', 'uv', 'C', 'J', 'W')}, T=re_[t_]), slim(781, 560), slim(1162, 620)]; o_ = np.cumsum([0] + [len(q['P']) for q in ps]); A = {k: np.concatenate([q[k] for q in ps]) for k in ('P', 'N', 'uv', 'C', 'J', 'W')}; A['T'] = np.concatenate([q['T'] + v for q, v in zip(ps, o_)]); np.savez('h14/hair.npz', **A); print('hair near', len(A['T']))
# far: every card in two or three pieces, plate and base thinned by thin.py (their uv kept)
import subprocess, os; big = np.isin(cnt[l[T[:, 0]]], (765, 781, 1162)); t = T[big]; u = np.unique(t); re = np.full(n, -1); re[u] = np.arange(len(u)); np.savez('h14/_b.npz', P=P[u], N=N[u], uv=uv[u], T=re[t]); subprocess.run([os.environ['BLENDER'], '-b', '--factory-startup', '--python', 'thin.py', '--', 'h14/_b.npz', 'h14/_b2.npz', '900'], capture_output=True); q = np.load('h14/_b2.npz'); from scipy.spatial import cKDTree; k = cKDTree(P[u]).query(q['P'])[1]; parts = [dict(P=q['P'], N=q['N'], uv=q['uv'], C=R[u][k], J=J[u][k], W=W[u][k], T=q['T'])]
for c in range(len(cnt)):
    if cnt[c] in (765, 781, 1162) or cnt[c] % 3 and cnt[c] % 2: continue
    i = np.flatnonzero(l == c); w = 3 if cnt[c] % 3 == 0 and cnt[c] != 24 and cnt[c] != 30 and cnt[c] != 36 else 2
    if len(np.unique(uv[i[:3], 1])) == 1: w = 3
    elif len(np.unique(uv[i[:2], 1])) == 1: w = 2
    g = i.reshape(-1, w)[:, [0, w - 1]]; r = np.linspace(0, len(g) - 1, 3 if len(g) > 10 else 2).round().astype(int); g = g[r]; f = np.array([e for a in range(len(g) - 1) for e in ([2 * a, 2 * a + 2, 2 * a + 3], [2 * a, 2 * a + 3, 2 * a + 1])]); ii = g.ravel(); s = (np.cross(P[ii][f[:, 1]] - P[ii][f[:, 0]], P[ii][f[:, 2]] - P[ii][f[:, 0]]) * N[ii][f].sum(1)).sum(1) < 0; f[s] = f[s][:, ::-1]; parts.append(dict(P=P[ii], N=N[ii], uv=uv[ii], C=R[ii], J=J[ii], W=W[ii], T=f))
o = np.cumsum([0] + [len(q['P']) for q in parts]); F = {a: np.concatenate([q[a] for q in parts]) for a in ('P', 'N', 'uv', 'C', 'J', 'W')}; F['T'] = np.concatenate([q['T'] + v for q, v in zip(parts, o)]); F['C'] = F['C'].astype(np.float32); np.savez('h14/hair_far.npz', **F); print('far', len(F['T']))

Sz = im.shape[0]; pm = np.zeros((Sz, Sz), np.uint8)
for c in np.flatnonzero(np.isin(cnt, (765, 781, 1162))):
    tt_ = T[l[T[:, 0]] == c]; zz = P[np.unique(tt_)][:, 2].mean(); print('sheet', cnt[c], 'z mean', zz.round(3), 'y', P[np.unique(tt_)][:, 1].min().round(3), 'uv', uv[np.unique(tt_)].min(0).round(2), uv[np.unique(tt_)].max(0).round(2))
    if P[np.unique(tt_)][:, 2].min() > -.03 or zz > .03: [cv2.fillConvexPoly(pm, (uv[q] * Sz).astype(np.int32), 1) for q in tt_]
np.save('h14/plate.npy', cv2.dilate(pm, np.ones((3, 3))) > 0)
