"""the numeric core of the bundle adjustment; face_points.py reads this file as text between the two marks (it is not run by itself)"""
import numpy as np, numba as nb
def rotm(fr):
    a, b, c = fr[0], fr[1], fr[2]; Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]); Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]); return Rz @ Rx @ Ry


@nb.njit(fastmath=True, cache=True)
def proj(R, fr, X, FL):
    q0 = R[0, 0] * X[0] + R[0, 1] * X[1] + R[0, 2] * X[2]; q1 = R[1, 0] * X[0] + R[1, 1] * X[1] + R[1, 2] * X[2]; q2 = R[2, 0] * X[0] + R[2, 1] * X[1] + R[2, 2] * X[2]; D = FL / (1923. * np.exp(fr[5])) - q2; return fr[3] + FL * q0 / D, fr[4] - FL * q1 / D, D


@nb.njit(parallel=True, fastmath=True, cache=True)
def solve_step(X, st, fi, uv, wt, Rs, dR, fr, FL, lam, S, b, rob):
    """accumulates the reduced camera system; returns the points' own parts for back substitution"""
    n = len(X); nk = len(fr); nt = 3; Sp = np.zeros((nt, nk * 6, nk * 6)); bp = np.zeros((nt, nk * 6)); cost = np.zeros(nt); Hi = np.zeros((n, 3, 3)); gx = np.zeros((n, 3))
    for t in nb.prange(nt):
        for i in range(t * n // nt, (t + 1) * n // nt):
            m = st[i + 1] - st[i]; Jp = np.zeros((m, 2, 6)); Jx = np.zeros((m, 2, 3)); r = np.zeros((m, 2)); w = np.zeros(m); H = np.zeros((3, 3)); g = np.zeros(3)
            for a in range(m):
                o = st[i] + a; k = fi[o]; R = Rs[k]; u, v, D = proj(R, fr[k], X[i], FL); r[a, 0] = u - uv[o, 0]; r[a, 1] = v - uv[o, 1]; e = np.sqrt(r[a, 0]**2 + r[a, 1]**2); w[a] = wt[o] * (1. if e < rob else rob / e); cost[t] += wt[o] * min(e, 3 * rob)
                D0 = FL / (1923. * np.exp(fr[k, 5])); q = R @ X[i]; f = FL / D
                for c in range(3):                                        # over the point
                    Jx[a, 0, c] = f * R[0, c] + f * q[0] / D * R[2, c]; Jx[a, 1, c] = -f * R[1, c] - f * q[1] / D * R[2, c]
                for c in range(3): dq = dR[k, c] @ X[i]; Jp[a, 0, c] = f * dq[0] + f * q[0] / D * dq[2]; Jp[a, 1, c] = -f * dq[1] - f * q[1] / D * dq[2]
                Jp[a, 0, 3] = 1.; Jp[a, 1, 4] = 1.; Jp[a, 0, 5] = f * q[0] / D * D0; Jp[a, 1, 5] = -f * q[1] / D * D0
                for c in range(3):
                    g[c] += w[a] * (Jx[a, 0, c] * r[a, 0] + Jx[a, 1, c] * r[a, 1])
                    for d in range(3): H[c, d] += w[a] * (Jx[a, 0, c] * Jx[a, 0, d] + Jx[a, 1, c] * Jx[a, 1, d])
            for c in range(3): H[c, c] = H[c, c] * (1 + lam) + 1e3
            Hv = np.linalg.inv(H); Hi[i] = Hv; gx[i] = g; W_ = np.zeros((m, 6, 3))
            for a in range(m):
                k = fi[st[i] + a] * 6
                for c in range(6):
                    bp[t, k + c] += w[a] * (Jp[a, 0, c] * r[a, 0] + Jp[a, 1, c] * r[a, 1])
                    for d in range(6): Sp[t, k + c, k + d] += w[a] * (Jp[a, 0, c] * Jp[a, 0, d] + Jp[a, 1, c] * Jp[a, 1, d])
                    for d in range(3): W_[a, c, d] = w[a] * (Jp[a, 0, c] * Jx[a, 0, d] + Jp[a, 1, c] * Jx[a, 1, d])
            for a in range(m):
                k = fi[st[i] + a] * 6; Y = W_[a] @ Hv
                for c in range(6): bp[t, k + c] -= Y[c, 0] * g[0] + Y[c, 1] * g[1] + Y[c, 2] * g[2]
                for e2 in range(m):
                    l = fi[st[i] + e2] * 6
                    for c in range(6):
                        for d in range(6): Sp[t, k + c, l + d] -= Y[c, 0] * W_[e2, d, 0] + Y[c, 1] * W_[e2, d, 1] + Y[c, 2] * W_[e2, d, 2]
    for t in range(nt): S += Sp[t]; b += bp[t]
    return cost.sum(), Hi, gx


@nb.njit(parallel=True, fastmath=True, cache=True)
def points(X, st, fi, uv, wt, Rs, fr, FL, rob, it):
    """each point alone against the poses held; its median miss (px) and its viewing spread (degrees)"""
    n = len(X); err = np.zeros(n); spread = np.zeros(n)
    for i in nb.prange(n):
        x = X[i].copy(); m = st[i + 1] - st[i]; es = np.zeros(m)
        for _ in range(it):
            H = np.eye(3) * 2e3; g = np.zeros(3)
            for a in range(m):
                o = st[i] + a; k = fi[o]; R = Rs[k]; u, v, D = proj(R, fr[k], x, FL); r0, r1 = u - uv[o, 0], v - uv[o, 1]; e = np.sqrt(r0 * r0 + r1 * r1); w = wt[o] * (1. if e < rob else rob / e); q = R @ x; f = FL / D; es[a] = e
                for c in range(3):
                    j0, j1 = f * R[0, c] + f * q[0] / D * R[2, c], -f * R[1, c] - f * q[1] / D * R[2, c]; g[c] += w * (j0 * r0 + j1 * r1)
                    for d in range(3): H[c, d] += w * (j0 * (f * R[0, d] + f * q[0] / D * R[2, d]) + j1 * (-f * R[1, d] - f * q[1] / D * R[2, d]))
            x -= np.linalg.solve(H, g)
        X[i] = x; err[i] = np.median(es); d = 1.
        for a in range(m):
            for c in range(a): d = min(d, np.abs(Rs[fi[st[i] + a]][2] @ Rs[fi[st[i] + c]][2]))
        spread[i] = np.degrees(np.arccos(min(d, 1.)))
    return err, spread


def mats(fr): e = 1e-5; Rs = np.stack([rotm(f) for f in fr]); dR = np.stack([np.stack([(rotm(f + np.eye(6)[c] * e) - rotm(f - np.eye(6)[c] * e)) / (2 * e) for c in range(3)]) for f in fr]); return Rs, dR




def gather(*a): raise NotImplementedError("face_points.py has its own")
