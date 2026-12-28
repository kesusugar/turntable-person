"""python game_head.py : a head made from the donor template (donor_man bent) -> game mesh with mouth, lids and all face keys, taken over from the donor woman's finished game head.
the donor woman's game vertex -> its place on the donor's dense face -> the same place (triangle number + barycentrics) on this person's dense face. No new mouth, no new keys to make.
-> head/face.npz ears neck eyes hair (space: metres of the head, eyes' level 1.54948) and head/*.png in the donor woman's atlas places"""
import sys, os, json, numpy as np, cv2
S = os.environ['TP_ASSETS']; TL = os.environ.get('TP_PORTRAIT_TOOLS') or os.environ['TP_REPO'] + '/tools/characters/portrait'; TT = os.environ.get('TP_TURNTABLE_TOOLS') or TL + '/../turntable'; sys.path[:0] = [TL, TT]
import tt, body_lib; from scipy.spatial import cKDTree; HD = S + '/example_man/best/r2'; DO = S + '/donor_man/parts_t/'; HG = S + '/donor_woman/body/game/'; OUT = 'head/'; os.makedirs(OUT, exist_ok=True)
step = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)**2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1)); unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12); ld = lambda f: {k: v for k, v in np.load(f, allow_pickle=True).items()}
hs = json.load(open(S + '/donor_woman/body/rig/model.json'))['head']; sit = body_lib.seat(hs); RH, SC = np.array(hs['R']), hs['scale']
def closest(P, V, T, k=16):
    """nearest place on a mesh: triangle, barycentrics, distance"""
    c = V[T].mean(1); _, near = cKDTree(c).query(P, k=k); best = np.full(len(P), 1e9); tri = np.zeros(len(P), int); B = np.zeros((len(P), 3))
    for j in range(k):
        t = near[:, j]; a, b, d = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]; ab, ac, ap = b - a, d - a, P - a; d1, d2, d3 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1); e1, e2 = (ap * ab).sum(1), (ap * ac).sum(1); den = d1 * d3 - d2 * d2 + 1e-24; v = (d3 * e1 - d2 * e2) / den; w = (d1 * e2 - d2 * e1) / den; q = np.stack([1 - v - w, v, w], 1); q = np.clip(q, 0, None); q /= q.sum(1, keepdims=True); p = a * q[:, :1] + b * q[:, 1:2] + d * q[:, 2:]; r = np.linalg.norm(P - p, axis=1); m = r < best; best[m] = r[m]; tri[m] = t[m]; B[m] = q[m]
    return tri, B, best
def onto(name, P):
    d, c = ld(DO + name + '.npz'), ld(HD + '/parts/%s.npz' % name); T0, T1 = d['T'].astype(np.int64), c['T'].astype(np.int64); assert len(T0) == len(T1), name; t, B, r = closest(P, sit(d['P'].astype(float)), T0)
    f = lambda A: (A[T1[t]] * B[..., None]).sum(1); g = lambda A: (A[T0[t]] * B[..., None]).sum(1); return f(c['P'].astype(float)), unit(f(c['N'].astype(float))), g(d['P'].astype(float)), r, d, c
def normals(P, T): f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros_like(P); [np.add.at(N, T[:, k], f) for k in range(3)]; return unit(N)
def welded(P, T): _, f, u = np.unique(np.round(P, 6), axis=0, return_index=True, return_inverse=True); u = u.ravel(); return normals(P[f], u[T])[u]
def repaint(name, box, size, extra=None):
    """the person's picture in the donor's uv; box in the 2048 atlas -> (h, w, 3) colour, normal (head space), mask"""
    d, c = ld(DO + name + '.npz'), ld(HD + '/parts/%s.npz' % name); T0, T1 = d['T'].astype(np.int64), c['T'].astype(np.int64); w, h = size; uv = d['uv'].astype(float); _, j, b1, b2 = tt.raster(uv[:, 0] * w - .5, uv[:, 1] * h - .5, np.ones(len(uv)), T0, w, h, False); m = j >= 0; t = T1[j[m]]; a, b = b1[m][:, None], b2[m][:, None]; g = lambda A: A[t[:, 0]] * (1 - a - b) + A[t[:, 1]] * a + A[t[:, 2]] * b; im = cv2.imread(HD + '/img/%s.png' % name)[..., :3].astype(np.float32); q = g(c['uv'].astype(float)); 
    from scipy.ndimage import distance_transform_edt; X = np.zeros((h, w), np.float32); Y = X.copy(); X[m], Y[m] = q[:, 0] * im.shape[1] - .5, q[:, 1] * im.shape[0] - .5; col = cv2.remap(im, X, Y, cv2.INTER_AREA if 0 else cv2.INTER_LINEAR); N = np.zeros((h, w, 3), np.float32); N[m] = unit(g(c['N'].astype(float))); P = np.zeros((h, w, 3), np.float32); P[m] = g(c['P'].astype(float)); ix = distance_transform_edt(~m, return_distances=False, return_indices=True); return col[ix[0], ix[1]], N[ix[0], ix[1]], P[ix[0], ix[1]], m
z = ld(HG + 'skin.npz'); u = z['uv'].astype(float) * 2048; T = z['T'].astype(np.int64); at = lambda x, y, w, h: ((u >= [x - .6, y - .6]) & (u <= [x + w + .6, y + h + .6])).all(1); KEYS = [k for k in z if k.startswith('key_')]
faceT = np.flatnonzero(at(0, 0, 1536, 1536)[T].all(1)); mouthT = np.flatnonzero(at(1536, 1280, 512, 256)[T].all(1)); n0 = 11590
eL, eR = np.flatnonzero(at(1536, 0, 512, 512)[T].all(1)), np.flatnonzero(at(1536, 512, 512, 512)[T].all(1))
def sub(ts, extra=()):
    t = T[ts]; i = np.unique(t); re = np.full(len(u), -1); re[i] = np.arange(len(i)); return i, re[t]
def take(ts, name):
    i, t = sub(ts); P0 = z['P'][i].astype(float); P, N, P0h, r, d, c = onto(name, P0); return i, t, P0, P, N, P0h, r, d, c
# ---- face and mouth: near the donor's skin by barycentrics, further off (the mouth's pocket, teeth, the lips' cut edges) by the movement of the skin round the lips
i, t, P0, P, N, P0h, r, d, c = take(np.r_[faceT, mouthT], 'Face_Portrait'); inv = lambda q: (q - np.array(hs['t'])) @ RH / SC + np.array(hs['origin']); H0 = inv(P0); deep = r > 4e-4
Dt = P[~deep] - P0h[~deep]; k_, w_ = cKDTree(P0h[~deep]).query(H0[deep], k=40)[::-1]; ww = 1 / (w_ + .002)**2; ww /= ww.sum(1, keepdims=True); P[deep] = H0[deep] + (Dt[k_] * ww[..., None]).sum(1); N[deep] = unit(z['N'][i][deep] @ RH); keys = {k: z[k][i].astype(float) @ RH / SC for k in KEYS}; print('face', len(i), 'points', len(t), 'triangles;', deep.sum(), 'inside the mouth')
globe = {s: ld(HD + '/parts/Face_Globe_%s.npz' % s) for s in 'LR'}
_, w1, wu = np.unique(np.round(P, 6), axis=0, return_index=True, return_inverse=True); wu = wu.ravel(); wt_ = wu[t]; ee = np.sort(np.r_[wt_[:, [0, 1]], wt_[:, [1, 2]], wt_[:, [2, 0]]], 1); ee = ee[ee[:, 0] != ee[:, 1]]; qe, ne = np.unique(ee, axis=0, return_counts=True); qe = qe[ne == 1]
for s, kn in (('L', 'key_eyeBlinkLeft'), ('R', 'key_eyeBlinkRight')):
    # ---- lids shut on this person's own opening: the hole's border, its upper half led down onto the lower half, the skin above follows less and less
    G = globe[s]['P'].astype(float); c = G.mean(0); V = P[w1]; q = np.unique(qe); q = q[(abs(V[q, 0] - c[0]) < .021) & (abs(V[q, 1] - c[1]) < .010)]; B_ = V[q]; xs = np.linspace(B_[:, 0].min(), B_[:, 0].max(), 25); up, lo = [], []
    for x in xs: m = abs(B_[:, 0] - x) < .0016; y = B_[m, 1]; up.append(y.max() if m.any() else np.nan); lo.append(y.min() if m.any() else np.nan)
    ok = np.isfinite(up); up, lo = np.interp(xs, xs[ok], np.array(up)[ok]), np.interp(xs, xs[ok], np.array(lo)[ok]); from scipy.ndimage import gaussian_filter1d as g1; up, lo = g1(up, .8), g1(lo, .8); print('opening', s, 'x', (xs[[0, -1]] * 1000).round(1), 'height mm', ((up - lo) * 1000).round(1)[::4].tolist(), 'border points', len(q)); tg = cKDTree(G[:, :2])
    def shut(Q):
        x, y = Q[:, 0], Q[:, 1]; u, l = np.interp(x, xs, up), np.interp(x, xs, lo); near = step(np.maximum(xs[0] - x, x - xs[-1]), .004, -.0005) * (np.abs(Q[:, 2] - c[2]) < .03); line = l + (u - l) * .10; h = y - (u + l) / 2; wu_ = np.where(y > (u + l) / 2, 1 - step(y - u, .0006, .0085), 0.); wl_ = np.where(y <= (u + l) / 2, 1 - step(l - y, .0002, .004), 0.); dy = (wu_ * (line - .0003 - u) + wl_ * (line - l)) * near; y2 = y + dy; d, k = tg.query(np.c_[x, y2], k=4); gz = G[k, 2].max(1); front = (d[:, 0] < .0035) & (np.abs(dy) > 2e-4); z2 = np.where(front, np.maximum(Q[:, 2], gz + .0009), Q[:, 2]); return np.stack([0 * x, dy, z2 - Q[:, 2]], 1)
    keys[kn] = np.where(deep[:, None], 0, shut(P)); SH = globals().setdefault('SH', {}); SH[s] = shut
wn = welded(P, t); N = np.where(deep[:, None], wn * np.sign((wn * N).sum(1, keepdims=True) + 1e-9), N); np.savez(OUT + 'face.npz', P=P, N=N, uv=z['uv'][i] , T=t, J=z['J'][i], W=z['W'][i], **keys)
for n, ts, nm in (('earL', eL, 'Face_Auricle_L'), ('earR', eR, 'Face_Auricle_R')):
    i, t, P0, P, N, *_ = take(ts, nm); np.savez(OUT + n + '.npz', P=P, N=N, uv=z['uv'][i], T=t, J=z['J'][i], W=z['W'][i])
for n, nm, sz in (('face', 'Face_Portrait', (1536, 1536)), ('earL', 'Face_Auricle_L', (512, 512)), ('earR', 'Face_Auricle_R', (512, 512))):
    col, Nn, Pn, m = repaint(nm, None, sz); cv2.imwrite(OUT + n + '.png', np.uint8(np.clip(col + .5, 0, 255))); np.savez(OUT + n + '_tex.npz', N=Nn, P=Pn, m=m)
# ---- lashes: with the skin they stand on
e = ld(HG + 'eyes.npz'); et = e['T'].astype(np.int64); lash = (e['uv'][:, 1] * 1024 > 770)[et].all(1); t = et[lash]; i = np.unique(t); re = np.full(len(e['P']), -1); re[i] = np.arange(len(i)); q = e['P'][i].astype(float); f = ld(OUT + 'face.npz'); hz = sub(np.r_[faceT, mouthT])[0]; F0 = inv(z['P'][hz].astype(float)); dd, j = cKDTree(F0).query(inv(q), k=6); ww = 1 / (dd + .0005)**2; ww /= ww.sum(1, keepdims=True); mv = ((f['P'] - F0)[j] * ww[..., None]).sum(1); ek = {}
Lq = inv(q) + mv
for s, kn in (('L', 'key_eyeBlinkLeft'), ('R', 'key_eyeBlinkRight')):          # (a lash goes with its root)
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; lt = re[t]; nl, lb = connected_components(coo_matrix((np.ones(2 * len(lt)), (np.r_[lt[:, 0], lt[:, 1]], np.r_[lt[:, 1], lt[:, 2]])), (len(i), len(i))), directed=False); K_ = np.zeros_like(Lq); root = cKDTree(f['P']).query(Lq)[1]; K_ = f[kn][root]; vm = e['uv'][i][:, 1]; base_ = np.zeros(len(i), bool)
    for c_ in range(nl): m_ = lb == c_; base_[m_] = vm[m_] > (vm[m_].min() + vm[m_].max()) / 2; bi = np.flatnonzero(m_ & base_); K_[m_] = K_[bi][cKDTree(Lq[bi][:, :1]).query(Lq[m_][:, :1])[1]]
    ek[kn] = K_
np.savez(OUT + 'lash.npz', P=inv(q) + mv, N=unit(e['N'][i] @ RH), uv=e['uv'][i], T=re[t], J=e['J'][i], W=e['W'][i], **ek); print('lashes', len(t))
