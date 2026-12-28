"""python st_body_frames.py NAME : the body video -> NAME_body/head/frames.npy (every third picture, 720 high enough: 720 x 960, cut to video.crop), alpha.npy, box.npy, in the form face_points.py reads (python face_points.py NAME_body)"""
import sys, os, numpy as np, cv2; from person import get
d, S = get(sys.argv[1] + '_body'); V = S['video']; x0, y0, w, h = V['crop']; W = d + '/head'; c = cv2.VideoCapture(S['face']); F, A, box, k = [], [], [], 0
def wall(im):          # what is not the grey room: its colour changes slowly, darker at the floor
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); H, W_ = im.shape[:2]; yy, xx = np.mgrid[0:H, 0:W_].astype(np.float32); u, v = xx / W_ * 2 - 1, yy / H * 2 - 1; B = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v, v**3, v**4, u * v * v, u * u * v, v**5, v**6], -1).reshape(-1, 12); ok = ((abs(xx - W_ / 2) > W_ * .34) | (yy < H * .03)) & ~((yy < 70) & (xx < 200))
    for _ in range(4): i = np.flatnonzero(ok.ravel())[::11]; co = np.linalg.lstsq(B[i], lab.reshape(-1, 3)[i], rcond=None)[0]; e = lab - (B @ co).reshape(H, W_, 3); dd = np.sqrt((.6 * e[..., 0])**2 + (1.6 * e[..., 1])**2 + (1.3 * e[..., 2])**2); ok &= dd < 5
    a = np.clip((dd - 6) / 9, 0, 1); a[:70, :200] = 0; n, lb, st, _ = cv2.connectedComponentsWithStats((a > .4).astype(np.uint8)); big = lb == 1 + np.argmax(st[1:, 4]); a = a * cv2.dilate(big.astype(np.uint8), np.ones((5, 5))); n, lb, st, _ = cv2.connectedComponentsWithStats((a < .5).astype(np.uint8)); a[(lb > 0) & (st[lb, 4] < 60)] = 1; return a
while True:
    ok, im = c.read()
    if not ok: break
    if k % 3 == 0: im = cv2.resize(im, (720, 960), interpolation=cv2.INTER_AREA); q = wall(im); F.append(im[y0:y0 + h, x0:x0 + w]); A.append(np.uint8(q[y0:y0 + h, x0:x0 + w] * 255)); p = np.argwhere(q > .5); t = p[(p[:, 0] > V['mid'][0]) & (p[:, 0] < V['mid'][1])]; box.append((k, p[:, 0].min(), t[:, 1].min(), t[:, 1].max(), p[:, 0].max()))
    k += 1
b = np.array(box); np.save(W + '/frames.npy', np.stack(F)); np.save(W + '/alpha.npy', np.stack(A)); np.save(W + '/box.npy', b); print(len(F), 'rows; frame, top, left, right, foot', b[::10].tolist()); cv2.imwrite(W + '/outline.png', np.vstack([np.hstack([F[i] for i in (0, 20, 31, 45, 62, 93)]), np.hstack([cv2.cvtColor(A[i], cv2.COLOR_GRAY2BGR) for i in (0, 20, 31, 45, 62, 93)])])[::2, ::2])
