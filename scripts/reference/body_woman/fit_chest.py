"""fit_chest.py WORK : all hair that lies on the shirt kept 5 mm clear of it, and bound to it where it lies (after hair15's fringe.py)"""
import sys, json, os, numpy as np; from cams import nrm; from scipy.spatial import cKDTree
W = sys.argv[1] + '/'; G = W + 'game/'; O = json.load(open(W + 'model.json'))['order']; nb = len(O); unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12); step = lambda x, a, b: (lambda h: h * h * (3 - 2 * h))(np.clip((x - a) / (b - a), 0, 1))
fs, fc = [np.load('fine/%s.npz' % q) for q in ('shirt', 'collar')]; shp = np.r_[fs['P'], fc['P'][96:240]] / 1000; shn = np.r_[nrm(fs['P'], fs['T']), nrm(fc['P'], fc['T'])[96:240]]; ts = cKDTree(shp); cl = dict(np.load(G + 'clothes.npz')); up = np.flatnonzero((cl['P'][:, 1] > 1.) & (abs(cl['P'][:, 0]) < .23)); tl = cKDTree(cl['P'][up])
def full(J, W_): F = np.zeros((len(J), nb)); np.add.at(F, (np.repeat(np.arange(len(J)), 4), J.astype(int).ravel()), W_.astype(float).ravel()); return F
Fc = full(cl['J'], cl['W'])[up]
for n in ('hair', 'hair_far', 'fringe', 'fringe_far'):
    if not os.path.exists(G + n + '.npz'): continue
    d = dict(np.load(G + n + '.npz')); P = d['P'].astype(float); P0 = P.copy()
    for _ in range(4): dd, k = ts.query(P, k=5); m = unit(shn[k].mean(1)); hh = ((P - shp[k].mean(1)) * m).sum(1); P = P + m * np.where((P[:, 1] < 1.345) & (dd[:, 0] < .06), np.where(hh > -.022, np.clip(.0055 - hh, 0, .03), 0), 0)[:, None]
    F = full(d['J'], d['W']); dd, k = tl.query(P); q = ((1 - step(P[:, 1], 1.255, 1.345)) * (.4 + .5 * (1 - step(dd, .012, .045))))[:, None]; F = F * (1 - q) + Fc[k] * q; o = np.argsort(-F, 1)[:, :4]; w = np.take_along_axis(F, o, 1); w = np.where(w < .01, 0, w); d['P'], d['J'], d['W'] = P.astype(np.float32), o.astype(np.int64), (w / w.sum(1, keepdims=True)).astype(np.float32); print(n, 'pushed', int((np.linalg.norm(P - P0, axis=1) > 5e-4).sum()), 'most mm', round(float(np.linalg.norm(P - P0, axis=1).max() * 1000), 1)); np.savez(G + n + '.npz', **d)
