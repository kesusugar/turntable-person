"""python frames_np.py NAME : the face video -> NAME/head/frames.npy (every third picture, 720 wide), alpha.npy (the person before the plain wall), box.npy, outline.png"""
import sys, numpy as np, cv2; from person import get
d, S = get(sys.argv[1]); W = d + '/head'; V = S['video']; x0, y0, w, h = V['crop']
def wall(im):
    """0..1 : not the grey wall (its light changes slowly from place to place): darker or lighter, or of another colour"""
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2LAB); H, W_ = im.shape[:2]; yy, xx = np.mgrid[0:H, 0:W_].astype(np.float32); u, v = xx / W_ * 2 - 1, yy / H * 2 - 1; B = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], -1).reshape(-1, 6); ok = (np.hypot(lab[..., 1], lab[..., 2] + 2) < 5) & (lab[..., 0] > 45) & (lab[..., 0] < 75); ok &= (yy < H * .12) | (abs(xx - W_ / 2) > W_ * .36); ok &= yy < H * .7
    for _ in range(4): i = np.flatnonzero(ok.ravel())[::7]; co = np.linalg.lstsq(B[i], lab.reshape(-1, 3)[i], rcond=None)[0]; bg = (B @ co).reshape(H, W_, 3); e = lab - bg; dd = np.sqrt((.75 * e[..., 0])**2 + (1.6 * e[..., 1])**2 + (1.3 * e[..., 2])**2); ok &= dd < 5
    a = np.clip((dd - 5) / 9, 0, 1); n, lb, st, _ = cv2.connectedComponentsWithStats((a > .4).astype(np.uint8)); big = lb == 1 + np.argmax(st[1:, 4]); a = a * cv2.dilate(big.astype(np.uint8), np.ones((5, 5))); n, lb, st, _ = cv2.connectedComponentsWithStats((a < .5).astype(np.uint8)); a[(lb > 0) & (st[lb, 4] < 500)] = 1; return a
c = cv2.VideoCapture(S['face']); F, A, box, k = [], [], [], 0
while True:
    ok, im = c.read()
    if not ok: break
    if k % 3 == 0:
        im = cv2.resize(im, (720, 960), interpolation=cv2.INTER_AREA); mk = im[12:44, 14:190]; mk[:] = cv2.inpaint(mk, cv2.dilate(((mk.min(2) > 165) & (mk.max(2) - mk.min(2) < 25)).astype(np.uint8), np.ones((5, 5))), 5, cv2.INPAINT_TELEA)          # (the mark in the corner)
        q = wall(im); F.append(im[y0:y0 + h, x0:x0 + w]); A.append(np.uint8(q[y0:y0 + h, x0:x0 + w] * 255)); p = np.argwhere(q[:V['eye_v'] + 60] > .5); u = p[p[:, 0] < V['eye_v'] - 20]; box.append((k, p[:, 0].min(), u[:, 1].min(), u[:, 1].max()))
    k += 1
np.save(W + '/frames.npy', np.stack(F)); np.save(W + '/alpha.npy', np.stack(A)); np.save(W + '/box.npy', np.array(box)); n = len(F); cv2.imwrite(W + '/outline.png', cv2.resize(np.vstack([np.hstack([F[i], cv2.cvtColor(A[i], cv2.COLOR_GRAY2BGR)]) for i in (0, n // 4, n // 2)]), None, fx=.5, fy=.5)); print(n, 'rows', np.array(box)[::8].tolist())
