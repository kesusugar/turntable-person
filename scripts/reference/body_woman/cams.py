"""the solved cameras of the body video, each with the picture's own sideways lean by rows (shifts.npy: the painted man sways, up to 6 px at the head)"""
import sys, os, numpy as np, cv2; S = os.environ['TP_WORK']; sys.path.insert(0, S + '/tools')
import hc_fit_views as fv, tt
ROWS = np.array([110., 215., 390., 640., 790.])
class Cam(fv.Head):
    def __init__(s, W=S + '/example_woman_body/head'):
        super().__init__(W); s.A = np.load(W + '/alpha.npy', mmap_mode='r'); s.sh = np.load('shifts.npy') if os.path.exists('shifts.npy') else np.zeros((len(s.k), 5))
    def at(s, yaw): return int(np.argmin(np.abs((s.yaw - yaw + 180) % 360 - 180)))
    def view(s, P, i): u, v, D = super().view(P, i); return u + np.interp(v, ROWS, s.sh[i]), v, D
    def al(s, i, k=5): a = cv2.morphologyEx((np.array(s.A[int(s.k[i]) % len(s.A)]) > 127).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); a = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((k, k))) if k else a; n, lb, st, _ = cv2.connectedComponentsWithStats(a); return (lb == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    def z(s, P, T, i): u, v, D = s.view(P, i); return tt.raster(u, v, D, T, 500, 960, False)
def nrm(P, T): g = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros_like(P); [np.add.at(N, T[:, a], g) for a in range(3)]; return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)
