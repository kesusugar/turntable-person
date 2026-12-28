"""The face's middle line from the outlines at true profile, both sides: midline.npz (mm: y, z per side; the mean used by refit.py).
python midline.py WORKDIR [above below]   (mm over / under the eyes, default 24 -104)"""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from hc_fit_views import Head, rotm
from person import get; d_, S_ = get(sys.argv[1]); W = d_ + '/head'; hi, lo = (float(a) for a in (sys.argv[2:4] or S_['video'].get('midline', (4, -104)))); H = Head(W); A = np.load(W + '/alpha.npy', mmap_mode='r'); ys = np.arange(hi, lo, -1.); out = {}
for side in S_['video'].get('sides', (1, -1)):
    Z = []
    for i in np.flatnonzero(np.abs(H.yaw - side * 90) < 9):
        f = H.fr[i]; Rm = rotm(f); a = cv2.GaussianBlur(np.array(A[int(H.k[i]) % len(A)]), (0, 0), .7).astype(float); col = []
        for y in ys:
            z = 85.
            for _ in range(12):                                                         # the point (0, y, z) whose picture lies on the outline
                u, v, D = H.view(np.array([[0., y, z]]), i); r = a[int(np.clip(round(float(v[0])), 0, a.shape[0] - 1))]; x = np.arange(len(r)); on = np.flatnonzero(r > 127); on = on[(on > 4) & (on < a.shape[1] - 5)]
                if not len(on): break
                e = on.max() if side > 0 else on.min(); n = e + side; e = e + side * (r[e] - 127) / max(r[e] - r[int(np.clip(n, 0, len(r) - 1))], 1); du = e + .5 * side - float(u[0]); g = H.fl / D[0] / 1000 * Rm[0, 2]; z += np.clip(du / g, -15, 15)
            col.append(z if len(on) else np.nan)
        # not exactly at profile the outline is not the middle line: weigh by how near
        Z.append(np.array(col)); print('yaw %.1f' % H.yaw[i], np.round(col[::12], 1).tolist())
    out[side] = np.nanmedian(Z, 0)
z_ = np.nanmean(np.stack(list(out.values())), 0); ok_ = np.isfinite(z_); print('outline', [(int(y), round(float(v), 1)) for y, v in zip(ys[::8], z_[::8])]); np.savez(W + '/midline.npz', y=ys[ok_], z=z_[ok_])
