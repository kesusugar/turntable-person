"""python lm_ba.py NAME : the head's marks read in several pictures (NAME/marks.json, and refit.px, lids, iris of picture 0) -> their places in space and the cameras of those pictures, solved together;
the corrections are spread over the pictures between. -> NAME/marks3d.npz (names, X mm in the part files' space), NAME/fit.npz (cams, all pictures), prints the misses in px of the 1080 picture"""
import sys, os, json, numpy as np; from ras import *; from person import get; from scipy.optimize import least_squares
d, S = get(sys.argv[1]); M = json.load(open(d + '/marks.json')); W = d + '/head'; ba = np.load(W + '/face_ba.npz'); EY = 1549.4829; AT = np.array([0, EY, 0]); n_ = len(np.load(W + '/box.npy')); G = S['refit']; K = 1.5
cam = lambda f: dict(yaw=f[0], pitch=f[1], roll=f[2], tx=f[3] * K, ty=f[4] * K, s=float(ba['pm']) * np.exp(f[5]) * K / 1000, D=float(ba['fl'] / ba['pm'] / np.exp(f[5]) * 1000), at=AT)
FR = {int(k) % n_ * 3: f.astype(float) for k, f in zip(ba['k'], ba['fr'])}; p0 = dict(G['px']); p0.update(eout_l=G['lids']['L']['up'][0], ein_l=G['lids']['L']['up'][-1], ein_r=G['lids']['R']['up'][-1], eout_r=G['lids']['R']['up'][0], iris_l=G['iris']['L'], iris_r=G['iris']['R']); [p0.pop(k) for k in list(p0) if k.startswith(('cheek', 'brow', 'root', 'bridge'))]
p0.update(M['pts'].pop('0', {})); V = [0] + [int(k) for k in M['pts']]; pts = {0: p0, **{int(k): v for k, v in M['pts'].items()}}; names = sorted({n for v in pts.values() for n in v}); ix = {n: i for i, n in enumerate(names)}; seen = {n: sum(n in v for v in pts.values()) for n in names}
X0 = np.zeros((len(names), 3))
for n in names:          # a first place: picture 0 at a likely depth
    uv = pts[0].get(n); z = 90. if not n.startswith(('eout', 'lobe', 'notch', 'ear')) else 70.
    if uv is None: X0[ix[n]] = [80, {'lobe': -36, 'notch': -4, 'ear_top': 20, 'ear_back': -4}.get(n, 0), {'ear_back': -24}.get(n, -5)]; continue
    c = cam(FR[0]); D_ = c['D'] - z; X0[ix[n]] = [(uv[0] * K - c['tx']) / c['s'] / c['D'] * D_, -(uv[1] * K - c['ty']) / c['s'] / c['D'] * D_, z]
F0 = np.stack([FR[v] for v in V]); pr = [(ix[n], ix[n[:-1] + 'r']) for n in names if n.endswith('_l') and n[:-1] + 'r' in ix]; mid = [ix[n] for n in ('nose_tip', 'nose_base', 'dip', 'lip_mid', 'low_lip', 'chin', 'philtrum', 'under_lip', 'chin_front') if n in ix]; sg = np.array([.09, .06, .06, 14, 14, .03])
def split(p): return F0 + p[:6 * len(V)].reshape(-1, 6) * sg, X0 + p[6 * len(V):].reshape(-1, 3)
def res(p):
    f, X = split(p); r = [p[:6 * len(V)] * .5, p[:6] * 6, (X - X0)[:, 2] / 40]
    for v, q in zip(V, f): i = [ix[n] for n in pts[v]]; w = np.array([.25 if n in ('chin', 'low_lip', 'under_lip', 'chin_front', 'philtrum') else .6 if n.startswith('ear') else .6 if n.startswith(('eout', 'nose_tip')) else 1. for n in pts[v]]); r.append(((project(X[i] + AT, cam(q))[:, :2] - np.array(list(pts[v].values())) * K) * w[:, None] / 2.).ravel())
    for a, b in pr: r.append([(X[a, 0] + X[b, 0]) / 2.5, (X[a, 1] - X[b, 1]) / 2.5, (X[a, 2] - X[b, 2]) / 1.5])
    r.append(X[mid, 0] / 1.5); return np.concatenate([np.ravel(a) for a in r])
o = least_squares(res, np.zeros(6 * len(V) + X0.size), loss='soft_l1', max_nfev=300); f, X = split(o.x)
for v, q in zip(V, f): i = [ix[n] for n in pts[v]]; e = np.linalg.norm(project(X[i] + AT, cam(q))[:, :2] - np.array(list(pts[v].values())) * K, axis=1); print(v, 'yaw %.1f (was %.1f) pitch %.1f roll %.1f size %.3f (%.3f)' % (*np.degrees([q[0], FR[v][0], q[1], q[2]]), np.exp(q[5]), np.exp(FR[v][5])), 'miss median %.1f' % np.median(e), 'worst', [(list(pts[v])[j], round(float(e[j]), 1)) for j in np.argsort(-e)[:4]])
for n in names: print(n, X[ix[n]].round(1).tolist(), end='; ')
ks = sorted(FR, key=lambda k: k if k > 180 else k + 360); val = lambda k: k if k > 180 else k + 360; kv = sorted(zip(map(val, V), f - F0), key=lambda a: a[0]); xs = [a[0] for a in kv]; ys = np.array([a[1] for a in kv]); lo = [val(60) if 0 in V else xs[0]]
xs2, ys2 = [], []
for a, b in zip(xs, ys): xs2.append(a); ys2.append(b); (a == 360) and (xs2.append(410), ys2.append(b))
xs2 = [310] + xs2 if min(xs2) < 300 else xs2; ys2 = [ys2[xs2.index(360) - 1 if xs2[0] == 310 else 0] * 0] + ys2 if xs2[0] == 310 else ys2; o_ = np.argsort(xs2); xs2, ys2 = np.array(xs2)[o_], np.array(ys2)[o_]
C = {'h%03d' % k: {a: (b.tolist() if a == 'at' else float(b)) for a, b in cam(FR[k] + np.array([np.interp(val(k), xs2, ys2[:, j]) for j in range(6)])).items()} for k in ks}; np.savez(d + '/marks3d.npz', names=names, X=X + AT); json.dump(C, open(d + '/cams.json', 'w'))
