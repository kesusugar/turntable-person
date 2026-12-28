import numpy as np; from cams import tt; unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
def shade(P, N, OP, OT, count=70, R_=900):
    """how open each place lies"""
    mid = (OP.min(0) + OP.max(0)) / 2; ext = np.linalg.norm(np.ptp(OP, 0)) / 2 + 10; num, den = np.zeros(len(P)), np.zeros(len(P)); k = np.arange(count) + .5; yy = 1 - 2 * k / count; r = np.sqrt(1 - yy * yy); g = np.pi * (3 - 5**.5) * k
    for d in np.stack([r * np.cos(g), yy, r * np.sin(g)], -1): a = unit(np.cross(d, [0, 1., .001] if abs(d[1]) < .9 else [1., 0, 0])); b = np.cross(d, a); pr = lambda Q: ((Q - mid) @ a / ext * R_ / 2 + R_ / 2, (Q - mid) @ b / ext * R_ / 2 + R_ / 2, 5000. - (Q - mid) @ d); u, v, z = pr(OP); zb = tt.raster(u, v, z, OT, R_, R_, False)[0]; zb = np.where(np.isfinite(zb) & (zb < 1e8), zb, 1e9); c = np.clip(N @ d, 0, 1); q = c > .03; uu, vv, zz = pr(P[q] + N[q] * 3); num[q] += c[q] * (zb[np.clip(vv.astype(int), 0, R_ - 1), np.clip(uu.astype(int), 0, R_ - 1)] > zz - 4); den += c
    return np.clip(num / np.maximum(den, 1e-6) * 1.05, 0, 1)
