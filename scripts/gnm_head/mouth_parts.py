"""The inside of a mouth for any head: two arches of ten teeth, each its own rounded shape, scalloped gums, a tongue with its
groove and a dark cavity with a palate. About 2,200 triangles, one picture patch (colour ramps) in the skin's own atlas.
    inside(wide, line, lip) -> [(name, P, uv 0..1 in the patch, T, how much it follows the jaw), ...]      ramps(w, h) -> BGR, rough
wide: half the distance between the lip corners (m); line(x): the closed lips' height; lip(x): their depth (z, forward +).
The upper row stands still and shows the lower 3 mm of its incisors; the lower row and the tongue go with the jaw."""
import numpy as np
step = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)**2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
#          width, height, thickness, point of the edge, how blunt the edge is, forward (mm): central, lateral, canine, premolar, molar
UPPER = [(8.5, 10.2, 6.8, 0., .30, 0.), (6.5, 9.0, 6.0, .2, .30, -.5), (7.4, 9.7, 7.6, .9, .42, .5), (6.8, 8.2, 8.6, .5, .75, .1), (9.8, 7.4, 10., .5, .9, 0.)]
LOWER = [(5.2, 8.8, 5.8, 0., .30, 0.), (5.7, 9.0, 6.0, .1, .30, 0.), (6.7, 9.9, 7.2, .8, .42, .4), (6.9, 8.2, 7.8, .5, .75, 0.), (10.6, 7.2, 9.6, .5, .9, 0.)]
TEETH, GUM, TONGUE, CAVE = range(4)
def ramps(w=512, h=256):
    """four ramps one above the other: x = how dark (0 lit .. 1 unseen), y = along the part"""
    d = (np.arange(w) + .5)[None] / w; t = (np.arange(h // 4) + .5)[:, None] / (h // 4); mix = lambda a, b, k: np.array(a, float) * (1 - k[..., None]) + np.array(b, float) * k[..., None]; one = np.ones((h // 4, w)); out = []
    tooth = mix((190, 170, 140), (216, 205, 188), step(t, .05, .6) * one); 
    for a in (tooth, mix((176, 84, 84), (206, 118, 114), t * one), mix((150, 62, 66), (204, 112, 112), step(t, 0, .8) * one), mix((150, 50, 50), (104, 28, 30), t * one)): f = (1 - d)**1.5; warm = np.stack([f**.86, f, f * .5 + f**1.12 * .5], -1); out.append(a * warm * .97 + (1 - f)[..., None] * np.array([44., 9., 10.]))
    rough = np.concatenate([np.full((h // 4, w), r) for r in (.25, .28, .42, .7)]); rough = rough + (1. - rough) * step(d, .25, .6); return np.concatenate(out)[..., ::-1].astype(np.float32), rough
def uv_of(kind, dark, along): return np.stack([.01 + .98 * np.clip(dark, 0, 1), (kind + .06 + .88 * np.clip(along, 0, 1)) / 4], -1)
def grid(a, b, close=False): i = np.arange(a * b).reshape(a, b); j = np.roll(i, -1, 1) if close else i[:, 1:]; k = i if close else i[:, :-1]; return np.r_[np.stack([k[:-1], j[:-1], k[1:]], -1).reshape(-1, 3), np.stack([j[:-1], j[1:], k[1:]], -1).reshape(-1, 3)]
def arch(half, deep, n=400):
    x = np.linspace(0, half, n); d = deep * (1 - np.clip(1 - (x / half)**2.2, 0, 1)**(1 / 2.2)); s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(d)))]; return lambda q: (np.interp(q, s, x), np.interp(q, s, d))
def inside(wide, line, lip, seed=5, show=(-3.3, -.9), follow_=.82, corners=.92, tongue=0., tongue_dark=1.):
    """show: how far the rows' edges stand from the closed lips (mm, + up); follow_: the lower row with the jaw; corners: how dark it gets there; tongue: higher (mm)"""
    rs = np.random.RandomState(seed); k = wide / .0245 * .001; y0 = float(line(0.)); z0 = float(lip(0.)) - 6.4 * k; parts = []
    fall = lambda X: corners * np.clip(np.abs(X) / (wide * .80), 0, 1)**2.8                                                 # the corners lie in the dark
    for up, row, half, edge, back in ((1, UPPER, 26., show[0], 0.), (0, LOWER, 24., show[1], 2.3)):
        at = arch(half, 45.); P_, U_, T_, c = [], [], [], 0; necks = []; sg = 1 if up else -1; follow = 0. if up else follow_
        for side in (1, -1):
            s = 0.
            for wd, hi, th, pt, blunt, fwd in row:
                m = s + wd / 2; s += wd * (.96 if up else .90); (x, d), (x1, d1), (x2, d2) = at(m), at(m - .8), at(m + .8); tan = np.array([x2 - x1, -(d2 - d1)]); tan /= np.hypot(*tan); turn = np.radians(rs.uniform(-3.5, 3.5)); tan = np.array([tan[0] * np.cos(turn) - tan[1] * np.sin(turn), tan[0] * np.sin(turn) + tan[1] * np.cos(turn)]); out = np.array([-tan[1], tan[0]]); e0 = edge + rs.uniform(-.25, .25) + (.5 if up and wd == 6.5 else 0) + sg * .035 * d
                t = np.array([0, .30, .62, .86, .97, 1.] if wd not in (6.8, 6.9, 9.8, 10.6) else [0, .45, .86, 1.])[:, None]; nr, na = len(t), 10 if len(t) == 6 else 8; a = np.linspace(0, 2 * np.pi, na, endpoint=False)[None] + np.pi / na; cs, sn = np.cos(a), np.sin(a); sq = lambda v: np.sign(v) * np.abs(v)**.72; u = sq(cs); q = sq(sn)
                width = np.interp(t, [0, .30, .62, .86, .97, 1], [.74, .90, 1., .99 - .05 * (pt > .7), .94 - .12 * (pt > .7), .82 - .20 * (pt > .7)]); thick = np.interp(t, [0, .35, .86, 1], [1., .95, .35 + .6 * blunt, .16 + .6 * blunt]); front = np.interp(t, [0, .3, .7, 1], [-.55, 0, -.10, -.75]) + fwd - (.35 * u * u * wd / 8)
                X = u * width * wd / 2; Z = np.where(q > 0, front - (1 - q) * th * thick * .5, front - th * thick * (.5 - .5 * q)); Y = e0 + sg * (hi * (1 - t)) + sg * -1 * 0; Y = Y + sg * (np.abs(u)**1.3 * pt * step(t, .55, 1.) + (0 if pt else .25 * np.abs(u)**4 * step(t, .8, 1.)))
                wx, wz = x + X * tan[0] + Z * out[0], -d - back + X * tan[1] + Z * out[1]; wx = wx * side; p = np.stack([wx * k, y0 + Y * k, z0 + wz * k], -1).reshape(-1, 3); dark = fall(p[:, 0]).reshape(X.shape) + (.34 if up else .16) * np.clip((np.abs(u) - .55) / .45, 0, 1)**2 + (0 if up else .10) + np.where(q < -.1, .35, 0) + (.55 if up else .35) * step(1 - t, .32, .85) + .012 * d; g = grid(nr, na, True)
                p = np.r_[p, p[-na:].mean(0)[None]]; o_ = (nr - 1) * na; g = np.r_[g, [[o_ + i, o_ + (i + 1) % na, o_ + na] for i in range(na)]]; P_.append(p); U_.append(np.r_[uv_of(TEETH, dark, np.broadcast_to(t, X.shape)).reshape(-1, 2), uv_of(TEETH, dark[-1:].mean(1), np.ones(1))]); T_.append(g + c); c += len(p); necks.append((side * m, e0 + sg * hi, wd, fwd))
        parts.append(('upper teeth' if up else 'lower teeth', np.concatenate(P_), np.concatenate(U_), np.concatenate(T_), follow))
        necks.sort(); cm = np.array([a[0] for a in necks]); q = np.unique(np.concatenate([[a[0] - a[2] * .49, a[0], a[0] + a[2] * .25] for a in necks] + [[necks[-1][0] + necks[-1][2] / 2]])); x, d = at(np.abs(q)); x = x * np.sign(q); (xa, da), (xb, db) = at(np.maximum(np.abs(q) - .5, 0)), at(np.abs(q) + .5); tx, tz = xb - xa, -(db - da); l = np.hypot(tx, tz); ox, oz = -tz / l * np.sign(q + 1e-9), tx / l
        i = np.argmin(np.abs(q[:, None] - cm), 1); nb = np.array(necks); rel = np.abs(q - cm[i]) / (nb[i, 2] / 2); neck = np.interp(q, cm, nb[:, 1]) - sg * (.2 + 2.0 * np.clip(rel, 0, 1)**2.2); rows = [(0., .1), (.9, .95), (4., 1.35), (8.5, .2)]
        p = np.concatenate([np.stack([(x + ox * o) * k, y0 + (neck + sg * h_) * k, z0 + (-d - back + oz * o) * k], -1) for h_, o in rows]); dark = np.concatenate([fall(x * k) + (.42 if up else .25) + .12 * j for j in range(4)]); parts.append(('upper gum' if up else 'lower gum', p, uv_of(GUM, dark, np.repeat([.0, .5, 1., 1.], len(q))), grid(4, len(q)), follow))
    a, b = 11, 9; v = np.linspace(0, 1, a)[:, None]; u = np.linspace(-1, 1, b)[None]; hw = 14.5 * np.interp(v, [0, .06, .2, .45, 1], [.30, .60, .88, 1., 1.]); X = u * hw; top = np.interp(v, [0, .08, .25, .6, 1], [-6.2, -3.6, -2.6, -1.2, -4.]) + tongue; Y = top - 4.2 * np.abs(u)**2.6 - 1.1 * np.exp(-(u / .16)**2) * step(v, .05, .3); Z = -9.6 - 30 * v + 2.2 * (1 - u * u) * (1 - v)
    p = np.stack([(X * k), y0 + Y * k, z0 + Z * k + 0 * X], -1).reshape(-1, 3); dark = (.10 + .16 * np.exp(-(u / .14)**2) + .62 * step(v, .08, .75) + .30 * np.abs(u)**2).ravel() * tongue_dark; parts.append(('tongue', p, uv_of(TONGUE, dark, np.broadcast_to(1 - .6 * v, X.shape).ravel()), grid(a, b), .8))
    return parts
def pocket(xs, line, lip, wide, web=.45, dark_=(.30, .55, .80, .90, .97, 1., .90, .70, .50, .25), near=1.):
    """from the upper lip's edge over the palate, down the throat, along the floor to the lower lip's edge: rows, how far each follows the jaw.
    web: how deep it is at the corners (1 = as in the middle); near: how dark there (they are shallow: red skin, no black hole)"""
    k = wide / .0245 * .001; up = np.stack([xs, line(xs), lip(xs)], -1); f = np.clip(1 - (np.abs(xs) / wide)**2.2, 0, 1)**.68; mid = np.array([0, float(line(0.)), float(lip(0.))]); R = [(1.02, 5, -3.2, 0), (1.22, 13, -8, 0), (1.25, 17, -26, 0), (1.1, 9, -40, 0), (.95, -6, -45, .3), (1.1, -19, -38, .75), (1.22, -19, -12, .9), (1.03, -9, -3.4, 1.)]
    rows, w, dark = [up], [0 * f], [0 * f + dark_[0]]
    for i, (sx, y, z, j) in enumerate(R): deep = np.array([[0, y * k, z * k]]) * (web + (1 - web) * f[:, None]); p = up * [sx, 1, 1] + deep; rows.append(p); w.append(j * (f if i == 7 else .35 + .65 * f) if j else 0 * f); dark.append(np.full(len(xs), dark_[i + 1]) * (near + (1 - near) * (f if near == 1 else f**2)))
    rows.append(up); w.append(f); dark.append(0 * f + dark_[-1]); n = len(rows); return np.concatenate(rows), np.concatenate(w), uv_of(CAVE, np.concatenate(dark), np.repeat(np.linspace(0, 1, n), len(xs))), grid(n, len(xs))
