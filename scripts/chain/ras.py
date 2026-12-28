"""A small depth-buffer renderer and other helpers for people made from turntable videos (numpy + numba, no Blender).
Camera: dict(yaw, pitch, roll [rad], tx, ty [px], s [px/mm at the head's middle], D [mm], at [x, y, z mm the turn's middle]).
yaw > 0: the person's own left side (+x) comes towards the picture's right... see project(): q = Rz(roll) Rx(pitch) Ry(yaw) (p - at); u = tx + s q.x f, v = ty - s q.y f, f = D / (D - q.z)"""
import numpy as np, cv2
from numba import njit
def rot(c):
    a, b, r = c['yaw'], c.get('pitch', 0.), c.get('roll', 0.); Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]); Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]]); return Rz @ Rx @ Ry
def project(P, c):
    q = (np.asarray(P, float) - c['at']) @ rot(c).T; f = c['D'] / (c['D'] - q[:, 2]); return np.stack([c['tx'] + c['s'] * q[:, 0] * f, c['ty'] - c['s'] * q[:, 1] * f, q[:, 2]], 1)
@njit(cache=True)
def raster(Q, T, H, W, cull):
    """Q: (n,3) px, py, depth (greater = nearer). -> triangle number, barycentrics, depth"""
    I = np.full((H, W), -1, np.int32); Z = np.full((H, W), -1e9, np.float32); B = np.zeros((H, W, 2), np.float32)
    for t in range(len(T)):
        a, b, c = Q[T[t, 0]], Q[T[t, 1]], Q[T[t, 2]]; ar = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(ar) < 1e-9 or (cull and ar > 0): continue
        x0, x1 = max(0, int(np.ceil(min(a[0], b[0], c[0])))), min(W - 1, int(np.floor(max(a[0], b[0], c[0])))); y0, y1 = max(0, int(np.ceil(min(a[1], b[1], c[1])))), min(H - 1, int(np.floor(max(a[1], b[1], c[1]))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / ar; v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / ar; w = 1 - u - v
                if u < -1e-6 or v < -1e-6 or w < -1e-6: continue
                z = w * a[2] + u * b[2] + v * c[2]
                if z > Z[y, x]: Z[y, x] = z; I[y, x] = t; B[y, x, 0] = u; B[y, x, 1] = v
    return I, B, Z
@njit(cache=True)
def raster_a(Q, T, H, W, uv, al, cut):
    """Q: (n,3) px, py, depth (greater = nearer). -> triangle number, barycentrics, depth"""
    I = np.full((H, W), -1, np.int32); Z = np.full((H, W), -1e9, np.float32); B = np.zeros((H, W, 2), np.float32)
    for t in range(len(T)):
        a, b, c = Q[T[t, 0]], Q[T[t, 1]], Q[T[t, 2]]; ar = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(ar) < 1e-9: continue
        x0, x1 = max(0, int(np.ceil(min(a[0], b[0], c[0])))), min(W - 1, int(np.floor(max(a[0], b[0], c[0])))); y0, y1 = max(0, int(np.ceil(min(a[1], b[1], c[1])))), min(H - 1, int(np.floor(max(a[1], b[1], c[1]))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / ar; v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / ar; w = 1 - u - v
                if u < -1e-6 or v < -1e-6 or w < -1e-6: continue
                z = w * a[2] + u * b[2] + v * c[2]
                if z > Z[y, x]:
                    p = w * uv[T[t, 0], 0] + u * uv[T[t, 1], 0] + v * uv[T[t, 2], 0]; q = w * uv[T[t, 0], 1] + u * uv[T[t, 1], 1] + v * uv[T[t, 2], 1]
                    if al[min(max(int(q * al.shape[0]), 0), al.shape[0] - 1), min(max(int(p * al.shape[1]), 0), al.shape[1] - 1)] < cut: continue
                    Z[y, x] = z; I[y, x] = t; B[y, x, 0] = u; B[y, x, 1] = v
    return I, B, Z
def inter(A, T, I, B): m = I >= 0; t = T[I[m]]; u, v = B[m][:, :1], B[m][:, 1:]; o = np.zeros(I.shape + (A.shape[1],), np.float32); o[m] = A[t[:, 0]] * (1 - u - v) + A[t[:, 1]] * u + A[t[:, 2]] * v; return o
def tex(im, uv): h, w = im.shape[:2]; return cv2.remap(im, (uv[..., 0] * w - .5).astype(np.float32), (uv[..., 1] * h - .5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def normals(P, T):
    f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); _, w = np.unique(np.round(P, 3), axis=0, return_inverse=True); w = w.ravel(); N = np.zeros((w.max() + 1, 3)); [np.add.at(N, w[T[:, a]], f) for a in range(3)]; N = N[w]; return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
def render(parts, c, H, W, bg=(150, 146, 143), light=(-.25, .35, 1.), amb=.62, flat=0.):
    """parts: [dict(P mm, T, uv, im BGR or BGRA, or col)] -> picture (what is clear is left out at alpha 100)"""
    out = np.full((H, W, 3), bg, np.float32); Zb = np.full((H, W), -1e9, np.float32); L = np.array(light) / np.linalg.norm(light); R = rot(c)
    for p in parts:
        Q = project(p['P'], c); see = 'im' in p and p['im'].shape[2] == 4; I, B, Z = raster_a(Q, p['T'].astype(np.int64), H, W, np.asarray(p['uv'], float), p['im'][..., 3], 100) if see else raster(Q, p['T'].astype(np.int64), H, W, p.get('cull', False)); m = I >= 0; N = p['N'] if 'N' in p else normals(np.asarray(p['P'], float), p['T']); n = inter(N @ R.T, p['T'], I, B); n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9; n = np.where(n[..., 2:] < 0, -n, n)
        if 'im' in p: col = tex(p['im'], inter(p['uv'], p['T'], I, B)).astype(np.float32); a = col[..., 3] if col.shape[2] == 4 else np.full((H, W), 255., np.float32); col = col[..., :3]
        else: col = np.full((H, W, 3), p['col'], np.float32); a = np.full((H, W), 255., np.float32)
        sh = flat + (1 - flat) * (amb + (1 - amb) * np.clip((n * L).sum(2), 0, 1) * 1.15); k = m & (Z > Zb) & (a > (40 if see else 100)); out[k] = (col * sh[..., None])[k]; Zb[k] = Z[k]
    return np.uint8(np.clip(out, 0, 255)), Zb
def ruled(a, c, step, x0=None):
    """mm lines of the plane through the turn's middle, for front and side views"""
    H, W = a.shape[:2]; o = a.copy(); r = range(-400, 2000, step)
    for v in r:
        y = int(c['ty'] - c['s'] * (v - c['at'][1])); x = int(c['tx'] + c['s'] * v)
        if 0 <= y < H: cv2.line(o, (0, y), (W, y), (255, 255, 0) if v % (step * 5) else (0, 0, 255), 1); cv2.putText(o, str(v), (2, y - 2), 0, .38, (0, 0, 255), 1)
        if 0 <= x < W: cv2.line(o, (x, 0), (x, H), (255, 255, 0) if v % (step * 5) else (0, 0, 255), 1); cv2.putText(o, str(v), (x + 2, 11), 0, .38, (0, 0, 255), 1)
    return o
