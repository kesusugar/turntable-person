"""python garments.py : the carved man cut into sewn pieces with turned-in hems; belt, flaps, collar, forearms, neck, joints -> fine/*.npz (P mm, T, chart), joints.json"""
from cams import *; import json, os; from scipy.sparse import coo_matrix; from scipy.ndimage import gaussian_filter1d as g1; from scipy.spatial import cKDTree
os.makedirs('fine', exist_ok=True); Z = json.load(open('seat.json')); b = np.load('body.npz'); P, T = b['P'].astype(float), b['T'].astype(np.int64); unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def adj(T, n): e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]]); L = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); L.data[:] = 1; return L, np.asarray(L.sum(1)).ravel()[:, None] + 1e-9
L, dg = adj(T, len(P))
for i in range(28): P = P + (.55 if i % 2 == 0 else -.57) * (L @ P / dg - P)
# where arms and hands stood before him the carving left lumps: evened there, the pockets', hems' and shoes' edges kept
st = lambda v, a, b_: np.clip((v - a) / (b_ - a), 0, 1)
def even(P):
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]; hem = np.minimum(st(abs(y - 965), 14, 34), 1); body = st(1440 - y, 0, 40) * hem; w = np.where(y > 965, .9 * body * (1 - .75 * st(z, 60, 110) * st(y, 1200, 1240)), .5 * st(y, 135, 180) * hem); w = np.where((y < 965) & (y > 700) & (x < 110) & (z > 40), 1. * hem, w); w = np.where((y < 780) & (y > 530) & (x > 135), .06, w); w = np.where(y < 135, .05 + .3 * (y < 95), w); w = np.where((y > 1090) & (y < 1210) & (x > 170), .12, w); return w[:, None]
wE = even(P); wE = (L @ wE) / dg
for i in range(260): P = P + wE * (.6 if i % 2 == 0 else -.575) * (L @ P / dg - P)
for i in range(60): P = P + (wE > .95) * .5 * (L @ P / dg - P)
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
y, x, z = P[:, 1], P[:, 0], P[:, 2]
hemS = lambda z: 969 - .10 * z          # the shirt's lower edge; the belt under it
hemT = lambda z: 108 + .19 * z
f = y - hemS(z); arm = {}
for s, o, i_, e in ((1, (285, 1186, 20), (199, 1142, 20), (275, 1089, 15)), (-1, (-302, 1185, 15), (-202, 1138, 15), (-282, 1089, 15))):
    o, i_, e = (np.array(q, float) for q in (o, i_, e)); h = unit(o - i_); a = unit(e - np.array([s * 180, 1360, -8.])); n = unit(a - (a @ h) * h); m = (o + i_) / 2; arm[s] = (m, n, a); X = s * x; reg = X > 188 + np.clip(1130 - y, 0, None) * .30; f = np.where(reg, -(P - m) @ n, f)
R, t, sc = np.array(Z['R']), np.array(Z['t']), Z['s']; sit = lambda p: sc * (np.asarray(p, float) * 1000 - [0, 1549.48, 0]) @ R.T + t
# the collar's fold line and the leaf's outer edge, read off the front, side and back pictures (half: his left; back .. front)
FO = np.array([[0, 1482, -52], [26, 1480, -47], [50, 1472, -28], [63, 1461, 0], [63, 1440, 38], [53, 1424, 62], [42, 1412, 77]], float); ED = np.array([[0, 1454, -70], [36, 1450, -66], [70, 1436, -42], [80, 1427, 0], [79, 1409, 31], [66, 1388, 62], [47, 1363, 88]], float); CX = 2.
yE = lambda q: np.interp(abs(q), [0, 28, 40, 60, 90, 120, 150, 180], [1428, 1428, 1400, 1424, 1447, 1453, 1463, 1469])
f = np.minimum(f, yE(np.degrees(np.arctan2(x - CX, z - 15))) - y); fv_ = np.where((z > 25) & (y > 1345) & (abs(x) < 80), abs(x - CX) - np.interp(y, [1350, 1400, 1424, 1445], [0, 14, 40, 52]), 99.); f = np.minimum(f, fv_); f = np.where(abs(f) < 1e-3, 1e-3, f)
Ps, Ts = biggest(*clip(P, T, f))
for l in loops(Ts):
    c = Ps[l].mean(0); smoothloop(Ps, l)
    if c[1] < 1050: Ps, Ts = flange(Ps, Ts, l, [((0, -1, 0), 3), ((0, 6, 0), 9), ((0, 30, 0), 14)]); print('shirt hem', len(l))
    elif abs(c[0]) > 150: s = np.sign(c[0]); n = arm[s][1]; Ps, Ts = flange(Ps, Ts, l, [(n * 1.5, 2.), (n * -2., 4.), (n * -34, 5.5)]); print('sleeve', s, len(l))
    else: Ps, Ts = flange(Ps, Ts, l, [((0, 0, 0), 1.5), ((0, 0, -2.), 3.5)]); print('neck line', len(l), c.round())
zm = -2 + 0 * Ps[:, 1]; sl = np.zeros(len(Ps)); ch = np.where(Ps[:, 2] > zm, 0, 1)
for s in (1, -1): m, n, a = arm[s]; X = s * Ps[:, 0]; q = X > 192 - np.clip(Ps[:, 1] - 1330, 0, None) * .15; ax_z = m[2] + ((Ps - m) @ a) * a[2]; ch = np.where(q, (2 if s > 0 else 4) + (Ps[:, 2] < ax_z), ch)
np.savez('fine/shirt.npz', P=Ps, T=Ts, chart=ch); print('shirt', len(Ts))
# ---- trousers
f = np.minimum(hemS(z) - 8 - y, y - hemT(z)); f = np.where(y > hemS(z) - 60, np.where(abs(x) > 215, -9., f), f); f = np.where((y > 700) & (abs(x) > 200 + np.clip(y - 740, 0, None) * -.03), np.minimum(f, 214 - abs(x)), f); f = np.where(abs(f) < 1e-3, 1e-3, f); Pt, Tt = biggest(*clip(P, T, f)); belt = None
for l in loops(Tt):
    c = Pt[l].mean(0); smoothloop(Pt, l)
    if c[1] > 700:
        belt = Pt[l].copy(); Pt, Tt = flange(Pt, Tt, l, [((0, 14, 0), 2), ((0, 34, 0), 8)]); print('waist', len(l), c.round())
    else: Pt, Tt = flange(Pt, Tt, l, [((0, -1., 0), 2.5), ((0, 3, 0), 5), ((0, 12, 0), 17)]); print('trouser hem', len(l), c.round())
lz = lambda y, s: np.interp(y, np.arange(100, 960, 20), [np.mean([q.min(), q.max()]) for q in [Pt[(abs(Pt[:, 1] - v) < 10) & (Pt[:, 0] * s > 0), 2] for v in np.arange(100, 960, 20)]])
s = np.where(Pt[:, 0] > 0, 1, -1); ch = np.where(s > 0, 0, 2) + (Pt[:, 2] < np.where(s > 0, lz(Pt[:, 1], 1), lz(Pt[:, 1], -1))); np.savez('fine/trousers.npz', P=Pt, T=Tt, chart=ch); print('trousers', len(Tt))
# ---- belt: a band 24 mm high round the trousers' top
a = np.arctan2(belt[:, 0], belt[:, 2] - 15); o = np.argsort(a); r = np.hypot(belt[:, 0], belt[:, 2] - 15); g = np.linspace(-np.pi, np.pi, 73)[:-1]; rr = np.interp(g, a[o], r[o], period=2 * np.pi); rr = g1(rr, 1.5, mode='wrap'); ring = lambda dy, off: np.stack([np.sin(g) * (rr + off), hemS(15 + np.cos(g) * rr) + dy, 15 + np.cos(g) * (rr + off)], 1); R = [ring(12, -3), ring(4, 1.5), ring(-1, 2.6), ring(-23, 2.6), ring(-24.5, 1.4), ring(-24.5, -4)]; Pb = np.concatenate(R); n = 72; Tb = []
for k in range(len(R) - 1):
    for i in range(n): j = (i + 1) % n; Tb += [[k * n + i, k * n + n + i, k * n + j], [k * n + j, k * n + n + i, k * n + n + j]]
Tb = np.array(Tb); N = nrm(Pb, Tb); Tb = Tb if (N * (Pb - [0, 965, 15])).sum(1).mean() > 0 else Tb[:, ::-1]; np.savez('fine/belt.npz', P=Pb, T=Tb, chart=(Pb[:, 2] < 0).astype(int), low=1)
# ---- shoes
f = hemT(z) + 1 - y; f = np.where(abs(f) < 1e-3, 1e-3, f); Pf, Tf = biggest(*clip(P, T, f), 2)
for l in loops(Tf): smoothloop(Pf, l); Pf, Tf = flange(Pf, Tf, l, [((0, 3, 0), 12), ((0, 10, 0), 30)]); print('shoe', len(l), Pf[l].mean(0).round())
lo = Pf[:, 1] < 6; Pf[lo, 1] = np.minimum(Pf[lo, 1], 0) * 0; Nf = nrm(Pf, Tf); s = Pf[:, 0] > 0; ch = np.where(s, 0, 3); cx = {}
for q, m in ((0, s), (1, ~s)): A = np.c_[Pf[m, 2], np.ones(m.sum())]; k = np.linalg.lstsq(A, Pf[m, 0], rcond=None)[0]; ch[m] += (Pf[m, 0] > A @ k)
ch = np.where((Nf[:, 1] < -.6) & (Pf[:, 1] < 12), np.where(s, 2, 5), ch); np.savez('fine/shoes.npz', P=Pf, T=Tf, chart=ch); print('shoes', len(Tf))
# ---- the chest's flaps: thin plates over the pockets, lifted at their lower edge
def plate(x0, x1, yt, yb, skew):
    nx, ny = 9, 4; front = Ps[(Ps[:, 2] > 30) & (abs(Ps[:, 0]) < 200)]; tr = cKDTree(front[:, :2]); G = []
    for lift in (0, 1):
        for j in range(ny + 1):
            for i in range(nx + 1): u, v = i / nx, j / ny; X = x0 + (x1 - x0) * u; Y = yt + (yb - yt) * v + skew * u + (2.5 * np.sin(np.pi * u) * -1 if j == ny else 0); d, k = tr.query([X, Y], k=6); w = 1 / (d + .5); zz = (front[k, 2] * w).sum() / w.sum(); G.append([X, Y, zz + (.8 + 2.6 * v if lift else -2.)])
    G = np.array(G); w = nx + 1; T_ = []
    for j in range(ny):
        for i in range(nx): a_ = w * (ny + 1) + j * w + i; T_ += [[a_, a_ + w, a_ + 1], [a_ + 1, a_ + w, a_ + w + 1]]
    rim = [j * w for j in range(ny + 1)] + [ny * w + i for i in range(1, w)] + [j * w + nx for j in range(ny - 1, -1, -1)] + [i for i in range(nx - 1, 0, -1)]; o_ = w * (ny + 1)
    for a_, b_ in zip(rim, rim[1:] + rim[:1]): T_ += [[a_, b_, a_ + o_], [b_, b_ + o_, a_ + o_]]
    T_ = np.array(T_); return G, (T_ if nrm(G, T_)[o_:, 2].mean() > 0 else T_[:, ::-1])
a_, ta = plate(-172, -44, 1276, 1243, 0); b_, tb = plate(47, 176, 1274, 1241, 0); np.savez('fine/flaps.npz', P=np.r_[a_, b_], T=np.r_[ta, tb + len(a_)], chart=np.r_[np.zeros(len(a_)), np.ones(len(b_))].astype(int), low=1)
# ---- collar and neck from the head's stage, seated with the head
R, t, sc = np.array(Z['R']), np.array(Z['t']), Z['s']; sit = lambda p: sc * (np.asarray(p, float) * 1000 - [0, 1549.48, 0]) @ R.T + t
H2 = S + '/example_man/best/r2/parts/'; from scipy.interpolate import PchipInterpolator as pc
def side(K, n=17): l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]; h = pc(l / l[-1], K)(np.linspace(0, 1, n)); return np.r_[(h * [-1, 1, 1])[:0:-1], h] + [CX, 0, 0]
hull_ = cKDTree(P); hn = nrm(P, T)
def snap(q, off, much): d, k = hull_.query(q, k=8); m = P[k].mean(1); n_ = unit(hn[k].mean(1)); h = ((m - q) * n_).sum(1); h = g1(np.clip(h + off, -much, much), 1.); return q + n_ * h[:, None], n_
F_, _ = snap(side(FO), 0., 5); E_, En = snap(side(ED), 6.5, 16); ax_ = np.array([CX, 0, 15.]); out_ = unit((F_ - ax_) * [1, 0, 1]); rows_ = [F_ - out_ * 8 - [0, 38, 0], F_ - out_ * 6 - [0, 12, 0], F_ - out_ * 3.5 + [0, -1, 0], F_ - out_ * 1.5 + [0, 1.6, 0]]
for w_, bu in ((.0, 0.), (.12, 1.5), (.4, 2.6), (.72, 2.4), (1., 0.)): rows_.append(F_ * (1 - w_) + E_ * w_ + unit(out_ + En * w_) * bu)
rows_ += [E_ - En * 2.2 + [0, .6, 0], (E_ * .6 + F_ * .4) - En * 3.5]; CPs = np.concatenate(rows_); n_c = len(F_); Tc = np.array([[a_, a_ + 1, a_ + n_c] if q == 0 else [a_ + 1, a_ + n_c + 1, a_ + n_c] for r_ in range(len(rows_) - 1) for a_ in range(r_ * n_c, r_ * n_c + n_c - 1) for q in (0, 1)]); mid_ = Tc[(Tc[:, 0] >= 6 * n_c) & (Tc[:, 0] < 7 * n_c)]; nn = np.cross(CPs[mid_[:, 1]] - CPs[mid_[:, 0]], CPs[mid_[:, 2]] - CPs[mid_[:, 0]]); Tc = Tc if (nn * (CPs[mid_[:, 0]] - [CX, 1420, 15])).sum(1).mean() > 0 else Tc[:, ::-1]; np.savez('fine/collar.npz', P=CPs, T=Tc, chart=np.where(np.arange(len(CPs)) // n_c < 4, 1, 0), low=1); print('collar', len(Tc)); H2 = S + '/example_man/best/r2/parts/'; c = np.load(H2 + 'Skin_Neck.npz'); np.savez('fine/neck.npz', P=sit(c['P']), T=c['T'], uv=c['uv'], chart=np.zeros(len(c['P']), int)); np.savez('fine/base.npz', P=P, T=T)
# ---- forearms: smooth rings on the hull, from inside the sleeve to the wrist
J = {}; wr = {1: np.array([372., 916, 38]), -1: np.array([-383., 921, 42])}
for s in (1, -1):
    m, n, a = arm[s]; w = wr[s]; start = m + n * 4; ax = unit(w - start); ln = np.linalg.norm(w - start); Q = P[(P[:, 0] * s > 188) & (y < 1190) & (y > 860)]
    for it in range(3):
        c = []; ts = np.arange(0, ln + 1, 12.)
        for q in ts: d = Q[abs((Q - start) @ ax - q) < 8]; d = d[np.linalg.norm(d - start - q * ax, axis=1) < 75]; c.append((d.min(0) + d.max(0)) / 2 if len(d) > 8 else start + q * ax)
        c = np.array(c); A = np.c_[ts**2, ts, np.ones(len(ts))]; co = np.linalg.lstsq(A, c, rcond=None)[0]; cen = A @ co; start = cen[0]; w2 = cen[-1]; ax = unit(w2 - start); ln = np.linalg.norm(w2 - start)
    tn = unit(np.gradient(cen, axis=0)); e1 = unit(np.cross(tn, [0, 0, 1.])); e2 = np.cross(e1, tn); g = np.linspace(-np.pi, np.pi, 21)[:-1]; RR = []
    for k in range(len(ts)):
        d = Q - cen[k]; m_ = (abs(d @ tn[k]) < 8) & (np.linalg.norm(d, axis=1) < 70); d = d[m_]; th = np.arctan2(d @ e1[k], d @ e2[k]); r = np.hypot(d @ e1[k], d @ e2[k]); F = np.c_[np.ones(len(th)), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)]; co = np.linalg.lstsq(F.T @ F + np.diag([0, 1, 1, 1, 1]) * .02 * len(th), F.T @ r, rcond=None)[0]; RR.append(np.c_[np.ones(20), np.cos(g), np.sin(g), np.cos(2 * g), np.sin(2 * g)] @ co)
    RR = np.array(RR); RR[:6] = RR[6:9].mean(0) * np.linspace(1.03, 1., 6)[:, None]; cen[:6] = cen[6] + (cen[9] - cen[6]) / 3 * (np.arange(6) - 6)[:, None]; RR = g1(RR, 1.6, axis=0, mode='nearest'); print('forearm', s, 'length', round(ln), 'radius', RR.mean(1).round().tolist(), 'wrist', cen[-1].round()); np.savez('fine/arm_%s.npz' % ('L' if s > 0 else 'R'), cen=cen, tn=tn, e1=e1, e2=e2, R=RR, ang=g)
for v in (470, 90, 860):
    for s in (1, -1): m = (abs(Pt[:, 1] - v) < 12) & (Pt[:, 0] * s > 0) if v > 100 else (abs(Pf[:, 1] - 80) < 12) & (Pf[:, 0] * s > 0); q = (Pt if v > 100 else Pf)[m]; print('leg', v, s, ((q.min(0) + q.max(0)) / 2).round())
for s in (1, -1): q = Pf[Pf[:, 0] * s > 0]; print('shoe', q.min(0).round(), q.max(0).round())
print('eyes', sit([[.0282, 1.5491, .0726], [-.0274, 1.554, .0667]]).round())
r = []
import glob
D = [(np.load(f)['P'], np.load(f)['T']) for f in ('fine/shirt.npz', 'fine/trousers.npz', 'fine/belt.npz', 'fine/shoes.npz', 'fine/flaps.npz', 'fine/collar.npz', 'fine/neck.npz')]; c = np.cumsum([0] + [len(p) for p, _ in D]); PA = np.concatenate([p for p, _ in D]); TA = np.concatenate([t + k for (_, t), k in zip(D, c)]).astype(np.int64); NA = nrm(PA, TA); H = Cam()
for a in (0, 45, 90, 180): i = H.at(a); H.sh[:] = 0; r.append(fv.clay(H, PA / Z['unit'] + [0, Z['floor'], 0], TA, NA, np.zeros(len(TA)), i, 500, 960)[0])
cv2.imwrite('garments.jpg', np.vstack([np.hstack([q[60:520, 60:440] for q in r]), np.hstack([q[480:, 60:440] for q in r])]))
