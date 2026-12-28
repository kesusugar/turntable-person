"""base_from_gnm.py NAME : a plain base head for shape.py, skin.py and keys.py out of the GNM fit itself, when no finished head of this person (made by hand or by the older chain) is there -> NAME/base/parts/*.npz, NAME/base/img/*.png
Parts: Face_Portrait, Skin_Neck, Face_Auricle_L/R, Face_Globe_L/R (balls of 16.6 mm radius with a cornea). Skin: the front, 45 and 90 degree pictures laid on by facing, mirrored for the unseen side.
A base solved from the video itself (profile, ears, neck) is better: the accepted heads had one."""
from gh import *
M = G(); P = M.at(V0); sk = M.tile == 1001; T3 = M.T[sk]; uv3 = M.z['uv'][sk]; N_ = 2048; os.makedirs(BASE + 'parts', exist_ok=True); os.makedirs(BASE + 'img', exist_ok=True)
k = np.c_[T3.reshape(-1), np.round(uv3.reshape(-1, 2) * 1e5)].astype(np.int64); _, i, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); vi = k[i, 0]; T = inv.reshape(-1, 3); uv = uv3.reshape(-1, 2)[i].astype(float).copy(); uv[:, 1] = 1 - uv[:, 1]; Pv, Nv = P[vi], normals(P, T3)[vi]
I, B, _ = raster(np.c_[uv * N_ - .5, np.zeros(len(uv))], T, N_, N_, False); m = I >= 0; pos, nor = inter(Pv, T, I, B)[m].astype(float), inter(Nv, T, I, B)[m].astype(float); C_ = np.zeros((m.sum(), 3)); W_ = np.full(m.sum(), 1e-9)
for v in (V0, V45, V90):
    c = cam(v); im = cv2.GaussianBlur(pic(v), (0, 0), .8).astype(np.float32); Z = raster(project(P, c), T3, 1440, 1080, False)[2]
    for sg in (1, -1):
        if v == V0 and sg < 0: continue
        q = project(pos * [sg, 1, 1], c); f = (nor * [sg, 1, 1]) @ rot(c).T[:, 2]; X, Y = [np.clip(np.round(a).astype(int), 0, b) for a, b in ((q[:, 0], 1079), (q[:, 1], 1439))]; w = np.clip(f, 0, 1)**6 * (q[:, 2] > Z[Y, X] - 1.5); C_ += im[Y, X] * w[:, None]; W_ += w
o = np.zeros((N_, N_, 3), np.float32); o[m] = C_ / W_[:, None]; g = np.zeros((N_, N_), np.float32); g[m] = W_ > .01; b = cv2.GaussianBlur(o * g[..., None], (0, 0), 25) / (cv2.GaussianBlur(g, (0, 0), 25) + 1e-4)[..., None]; o = np.uint8(np.clip(np.where(g[..., None] > 0, o, b), 0, 255))
for n in ('Face_Portrait', 'Skin_Neck'): cv2.imwrite(BASE + 'img/%s_7.png' % n, o)
neck = np.clip(M.z['W'][0][vi], 0, 1); low = np.clip((1420 - Pv[:, 1]) / 60, 0, 1); J = np.tile(np.uint8([6, 5, 4, 0]), (len(vi), 1)); W = np.float32(np.stack([1 - neck, neck * (1 - low), neck * low, neck * 0], 1))
def put(n, keep):
    t = T[keep]; u = np.unique(t); re = np.full(len(vi), -1); re[u] = np.arange(len(u)); np.savez_compressed(BASE + 'parts/%s.npz' % n, P=np.float32(Pv[u] / 1000), T=re[t].astype(np.int32), uv=np.float32(uv[u]), N=np.float32(Nv[u]), J=J[u], W=W[u]); print(n, len(t), 'triangles')
ear = M.g('ears')[vi][T].all(1); lowp = Pv[T][:, :, 1].mean(1) < 1462; inside = (M.g('mouth_sock')[vi] | (M.g('eye_sockets')[vi] & ~M.g('skin_exterior')[vi]))[T].all(1); left = Pv[T][:, :, 0].mean(1) > 0
put('Face_Portrait', ~ear & ~lowp & ~inside); put('Skin_Neck', lowp); put('Face_Auricle_L', ear & left); put('Face_Auricle_R', ear & ~left)
th, ph = np.meshgrid(np.radians(np.linspace(0, 180, 61)), np.radians(np.arange(0, 360, 6))); dr = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1); r = 16.6 + 1. * np.exp(-(np.degrees(th) / 28)**4); ns, nt = th.shape; ix = np.arange(ns * nt).reshape(ns, nt); a, b_, c_, d_ = ix[:, :-1], np.roll(ix, -1, 0)[:, :-1], np.roll(ix, -1, 0)[:, 1:], ix[:, 1:]; TB = np.concatenate([np.stack([a, b_, c_], -1).reshape(-1, 3), np.stack([a, c_, d_], -1).reshape(-1, 3)])
for s, n in (('L', 'left_eye'), ('R', 'right_eye')):
    e = P[M.g(n)]; ce = (e.min(0) + e.max(0)) / 2; ce[2] = e[:, 2].max() - 17.6 - float(HN.get('eyes_forward', 1.5)); X = (ce + dr * r[..., None]).reshape(-1, 3); np.savez_compressed(BASE + 'parts/Face_Globe_%s.npz' % s, P=np.float32(X / 1000), T=TB.astype(np.int32), uv=np.float32(np.stack([.5 + th * np.cos(ph) / 6.3, .5 - th * np.sin(ph) / 6.3], -1).reshape(-1, 2)), N=np.float32(dr.reshape(-1, 3))); print('ball', s, ce.round(1).tolist(), 'GNM ball radius %.1f' % ((e.max(0) - e.min(0))[0] / 2))