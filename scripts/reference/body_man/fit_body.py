"""python fit_body.py [outline] [seat] : the carved man brought back out to the video's outlines (carving and smoothing shrink him 5 mm), set on the floor in metres;
the finished head seated on him by its outline in 12 pictures -> body.npz (P mm: y from the floor, his height as HEIGHT), seat.json (body mm = s * (head mm - eye level) @ R.T + t; unit, floor)"""
import sys, json, numpy as np, cv2; S = os.environ['TP_WORK']; sys.path.insert(0, S + '/tools')
from cams import *; from scipy.sparse import coo_matrix; from scipy.optimize import minimize
HEIGHT = 1720.; H = Cam(); al = lambda i: H.al(i, 0); n = len(H.k)
if len(sys.argv) < 2 or 'outline' in sys.argv:
    z = np.load('hull.npz'); P, T = z['P'].astype(float), z['T'].astype(np.int64); e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); L = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(P),) * 2).tocsr(); L.data[:] = 1; dg = np.asarray(L.sum(1)).ravel()
    def nrm(P): g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros_like(P); [np.add.at(N, T[:, a], g) for a in range(3)]; return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
    ang = np.arange(-180, 180, 9); vs = [H.at(a) for a in ang]; sds = []
    for i in vs: a = cv2.morphologyEx(al(i), cv2.MORPH_OPEN, np.ones((5, 5))); sds.append(cv2.distanceTransform(a, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - a, cv2.DIST_L2, 5))
    for it in range(7):
        N = nrm(P); u_, v_ = np.zeros(len(P)), np.full(len(P), 1e-3); ms = []
        for i, sd in zip(vs, sds):
            u, v, D = H.view(P, i); h, w = sd.shape; zb = tt.raster(u, v, D, T, w, h, False)[0]; m = np.isfinite(zb) & (zb < 1e8); inn = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); iu, iv = np.clip(u.round().astype(int), 0, w - 1), np.clip(v.round().astype(int), 0, h - 1); nz = (N @ fv.rotm(H.fr[i]).T)[:, 2]; r = np.flatnonzero((inn[iv, iu] < 2.6) & (abs(nz) < .35)); o = sd[iv[r], iu[r]] * D[r] * 1000 / H.fl; g = abs(o) < 22; r, o = r[g], o[g]; ms.append(np.median(o)); wt = 1 - abs(nz[r]) / .4; np.add.at(u_, r, o * wt); np.add.at(v_, r, wt)
        for _ in range(26): u_, v_ = (L @ u_) / dg * .5 + u_ * .5, (L @ v_) / dg * .5 + v_ * .5
        P = P + N * np.clip(u_ / v_, -8, 8)[:, None] * .8
        for q in (.4, -.42): P = P + q * ((L @ P) / dg[:, None] - P)
        print('outline', it, 'miss of the rim mm', np.round(np.median(ms), 2), np.round(np.percentile(ms, [10, 90]), 1), flush=True)
    i = H.at(0); a = al(i); rows = np.flatnonzero(a.any(1)); foot = P[:, 1].min(); top = [];
    for i in vs[::4]: r0 = np.flatnonzero(al(i).any(1))[0]; f = H.fr[i]; D = H.fl / (H.pm * np.exp(f[5])); top.append((f[4] - r0 - .0) * D / H.fl * 1000)
    top = np.median(top); lowq = P[P[:, 1] < foot + 60]; foot = np.percentile(P[:, 1], .15); k = HEIGHT / (top - foot); print('top', top, 'foot', foot, 'factor', k); np.savez('body.npz', P=((P - [0, foot, 0]) * k).astype(np.float32), T=T.astype(np.int32), N=nrm(P).astype(np.float32)); json.dump(dict(unit=k, floor=foot), open('seat.json', 'w'))
Z = json.load(open('seat.json')); K, FL = Z['unit'], Z['floor']; view = lambda Q, i: H.view(Q / K + [0, FL, 0], i)
if len(sys.argv) < 2 or 'seat' in sys.argv:
    c, V, F = 0, [], []
    for f in ('face', 'earL', 'earR'): d = np.load('head/%s.npz' % f); V.append(d['P']); F.append(d['T'] + c); c += len(d['P'])
    d = np.load(S + '/example_man/best/r2/parts/Hair.npz'); kt = d['T'][:9393]; V.append(d['P']); F.append(kt + c); V = np.concatenate(V).astype(float) * 1000 - [0, 1549.48, 0]; F = np.concatenate(F).astype(np.int64); F = F[(V[F][:, :, 1] > -108).all(1)]; vs = [H.at(a) for a in range(-180, 180, 30)]; als = [al(i) for i in vs]
    def rot(p): return fv.rotm([p[0], p[1], p[2]])
    place = lambda p: p[3] * V @ rot(p).T + p[4:7]
    def cost(p, show=False):
        Q = place(p); c = 0; ims = []
        for i, a in zip(vs, als):
            u, v, D = view(Q, i); zb = tt.raster(u, v, D, F, a.shape[1], a.shape[0], False)[0]; m = np.isfinite(zb) & (zb < 1e8); chin = view(p[3] * np.array([[0, -100., 60.]]) @ rot(p).T + p[4:7], i)[1][0]; b = a[:int(chin) - 6] > 0; q = m[:int(chin) - 6]; c += (b ^ q).sum() / len(vs)
            if show: x0 = int(u.mean()) - 60; ims.append(np.dstack([a * 120, m * 200, a * 120]).astype(np.uint8)[20:200, x0:x0 + 120])
        return (c, ims) if show else c
    p = np.array([0, 0, 0, 1.09, 0, 1595., 10.]); step = np.array([.05, .05, .03, .04, 8, 10, 10.])
    for _ in range(3): r = minimize(cost, p, method='Nelder-Mead', options=dict(initial_simplex=np.vstack([p] + [p + np.eye(7)[k] * step[k] for k in range(7)]), maxiter=260, xatol=1e-3, fatol=.05)); p = r.x; step = step * .5; print('seat', r.fun.round(1), 'px', p.round(3), flush=True)
    c, ims = cost(p, True); cv2.imwrite('seat.jpg', np.hstack(ims)); Z.update(p=p.tolist(), s=p[3], R=rot(p).tolist(), t=p[4:7].tolist()); json.dump(Z, open('seat.json', 'w')); print('eyes at', p[5])
B = np.load('body.npz'); P, T, N = B['P'].astype(float), B['T'].astype(np.int64), B['N']; r = []
for a in (0, 45, 90, 180, -90):
    i = H.at(a); c, j, _ = fv.clay(H, P / K + [0, FL, 0], T, N, np.zeros(len(T)), i, 500, 960); a_ = al(i) > 0; m = j >= 0; c[a_ & ~m] = (0, 0, 255); c[m & ~a_] = (0, 255, 0); r.append(c)
cv2.imwrite('body.jpg', np.hstack(r))
