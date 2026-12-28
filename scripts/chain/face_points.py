"""A turning head in a video -> its pose in every kept frame and a cloud of measured skin points.
python face_points.py WORKDIR CONFIG.json   (after video_head.py: frames.npy, alpha.npy, box.npy: every third frame of one turn)
-> face_ba.npz: k, fr (yaw, pitch, roll, tx, ty, log size), X (m, x picture right, y up, z to the front; 0 = the head's middle at
eye level), n, col (BGR), err (px), sp (degrees seen over), home. The numeric core is the turntable's (bundle.py), used as it is.
CONFIG["video"]: focal (px), per_metre (px a metre at the head's middle), eye_v (row of the eyes, frame 0), turn (+1/-1), reach (degrees)."""
import sys, json, os, time, re
import numpy as np, cv2, numba as nb
from person import get; d_, S_ = get(sys.argv[1]); W = d_ + '/head'; C = S_['video']; cv2.setNumThreads(2); HERE = os.path.dirname(os.path.abspath(__file__)); t0 = time.time()
src = open(HERE + '/hc_bundle.py', encoding='utf8').read(); a, b = src.index('def rotm(fr):'), src.index('def gather('); core = src[a:b].replace('1923.', '%f' % C['per_metre']).replace('nt = 3', 'nt = 2').replace(', cache=True', ''); exec(core)
FL = C['focal']; PM = C['per_metre']; F = np.load(W + '/frames.npy', mmap_mode='r'); A = np.load(W + '/alpha.npy', mmap_mode='r'); nK, h, w = A.shape; h = min(h, C.get('rows', h)); F = F[:, :h]; A = A[:, :h]; box = np.load(W + '/box.npy'); X0 = C['crop'][0]
LOOP = C.get('loop', False)                          # all the way round (short hair that sits on the skull): the closed circle fixes the turn, and with it the depth
R = nK // 2 if LOOP else int(round(C.get('reach', 90) / 360 * nK)); IDX = np.arange(-R, R) if LOOP else np.arange(-R, R + 1); IDX = np.arange(int(np.ceil((C['from'] - 3 * nK) / 3)), C['to'] // 3 + 1) if 'from' in C else IDX; n = len(IDX); R = int(np.flatnonzero(IDX == 0)[0]) if not LOOP else R; fid = IDX % nK; nx = lambda i: (i + 1) % n; LINKS = n if LOOP else n - 1
g = [cv2.createCLAHE(C.get('clahe', 2.), (8, 8)).apply(cv2.cvtColor(np.array(F[i]), cv2.COLOR_BGR2GRAY)) for i in fid]
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); dis.setFinestScale(0); dis.setVariationalRefinementIterations(8); FLOW = np.zeros((LINKS, 2, h, w, 2), np.float16)          # (in memory: 3 MB a picture and way)
for i in range(LINKS): FLOW[i, 0] = dis.calc(g[i], g[nx(i)], None); FLOW[i, 1] = dis.calc(g[nx(i)], g[i], None)
print('flow %.0f s' % (time.time() - t0), flush=True)
def smp(I, p):
    o = [cv2.remap(I, q[:, 0].astype(np.float32).reshape(-1, 1), q[:, 1].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1e6).reshape(len(q), -1) for q in np.array_split(p, len(p) // 30000 + 1)]; return np.concatenate(o)
def skin(i):
    lab = cv2.cvtColor(cv2.GaussianBlur(np.array(F[fid[i]]), (0, 0), 1.).astype(np.float32) / 255, cv2.COLOR_BGR2LAB); return (np.array(A[fid[i]]) > 230) & (lab[..., 0] > 38) & (lab[..., 1] > 5) & (lab[..., 2] > 6), (np.array(A[fid[i]]) > 230) & ((lab[..., 0] < 42) | C.get('all', False))
POSE0 = np.zeros((n, 6)); bx = (box[:, 2] + box[:, 3]) / 2. - X0; top = box[:, 1].astype(float); sm = lambda v: np.convolve(np.r_[v[-3:], v, v[:3]], np.ones(7) / 7, 'valid')
POSE0[:, 0] = C.get('turn', 1) * IDX / nK * 2 * np.pi; POSE0[:, 3] = sm(bx)[fid]; POSE0[:, 4] = C['eye_v'] - C['crop'][1]
if 'yaw' in C: ty_ = np.array(C['yaw'], float); POSE0[:, 0] = np.radians(np.interp((IDX * 3) % (3 * nK) + (IDX >= 0) * 3 * nK, ty_[:, 0], ty_[:, 1]))
def track(i, pts, reach):
    o = [(i, pts.copy(), np.ones(len(pts), bool))]
    for sg in (1, -1):
        p, ok, a = pts.copy(), np.ones(len(pts), bool), i
        for s in range(reach):
            b = (a + sg) % n if LOOP else a + sg
            if b < 0 or b >= n: break
            f, r = (FLOW[a, 0], FLOW[a, 1]) if sg == 1 else (FLOW[b, 1], FLOW[b, 0]); d = smp(np.asarray(f, np.float32), p); q = p + d; e = smp(np.asarray(r, np.float32), q); ok = ok & (np.abs(d + e).max(1) < .6) & (q[:, 0] > 3) & (q[:, 0] < w - 4) & (q[:, 1] > 3) & (q[:, 1] < h - 4); p = np.where(ok[:, None], q, p); a = b; o.append((b, p.copy(), ok.copy()))
    return o
def gather(grid, reach, per=None):
    rs = np.random.RandomState(0); st, fi, uv, home, px = [0], [], [], [], []
    for i in range(n):
        sk, ha = skin(i); m = sk | (ha & (np.arange(h)[:, None] < POSE0[i, 4] + C.get('hair', 0.) * PM)); m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; yy, xx = np.mgrid[2:h:grid, 2:w:grid]; q = np.stack([xx.ravel(), yy.ravel()], -1); q = q[m[q[:, 1], q[:, 0]]]; q = q[(np.abs(q[:, 0] - POSE0[i, 3]) < C.get('half', .135) * PM) & (q[:, 1] < POSE0[i, 4] + C['chin'] * PM)]
        if per and len(q) > per: q = q[rs.choice(len(q), per, replace=False)]
        if not len(q): continue
        t = track(i, q.astype(float), reach); Fi = np.array([x[0] for x in t]); P = np.stack([x[1] for x in t], 1); V = np.stack([x[2] for x in t], 1); good = V.sum(1) >= 5; P, V, q = P[good], V[good], q[good]; st += (st[-1] + np.cumsum(V.sum(1))).tolist(); fi.append(np.broadcast_to(Fi, V.shape)[V]); uv.append(P[V]); home += [i] * len(q); px.append(q)
    return np.array(st), np.concatenate(fi), np.concatenate(uv), np.array(home), np.concatenate(px)
def start(px, home, fr, Rs):
    zc = .06; d0 = FL / (PM * np.exp(fr[home, 5])); X = np.stack([(px[:, 0] - fr[home, 3]) * (d0 - zc) / FL, -(px[:, 1] - fr[home, 4]) * (d0 - zc) / FL, np.full(len(home), zc)], -1); return np.einsum('nji,nj->ni', Rs[home], X)
fr = POSE0.copy(); mid = R; st, fi, uv, home, px = gather(6, 7, 420); wt = np.ones(len(fi)); print('tracks', len(home), 'views', len(fi), '%.0f s' % (time.time() - t0), flush=True); Rs, dR = mats(fr); X = start(px, home, fr, Rs); err, sp = points(X, st, fi, uv, wt, Rs, fr, FL, 2., 15); print('start: median miss %.2f px' % np.median(err), flush=True)
act = np.ones(n * 6, bool); act[mid * 6:mid * 6 + 3] = False; act[mid * 6 + 5] = False; ia = np.flatnonzero(act); lam = 1e-3
for it in range(45):
    rob = max(.4, 3. * .86**it); S = np.zeros((n * 6, n * 6)); b = np.zeros(n * 6); c, Hi, gx = solve_step(X, st, fi, uv, wt, Rs, dR, fr, FL, lam, S, b, rob); nobs = np.bincount(fi, minlength=n).mean()
    for i in range(LINKS):
        for c_, sg in ((1, .02), (2, .02), (5, .006)): p, q = i * 6 + c_, nx(i) * 6 + c_; ww = nobs * .005 / sg**2; e = fr[i, c_] - fr[nx(i), c_]; S[p, p] += ww; S[q, q] += ww; S[p, q] -= ww; S[q, p] -= ww; b[p] += ww * e; b[q] -= ww * e
    # the turning point is the head's middle: where the outline's middle lies, loosely
    for i in range(n): ww = nobs * .0005; S[i * 6 + 3, i * 6 + 3] += ww; b[i * 6 + 3] += ww * (fr[i, 3] - POSE0[i, 3]); ww = nobs * .02 / .03**2 * .02; S[i * 6 + 5, i * 6 + 5] += ww; b[i * 6 + 5] += ww * fr[i, 5]
    Q = S[np.ix_(ia, ia)]; Q[np.diag_indices(len(ia))] *= 1 + lam; dp = np.zeros(n * 6); dp[ia] = np.linalg.solve(Q, -b[ia]); lim = np.tile([.08, .06, .06, 9, 9, .03], n); dp = np.clip(dp, -lim, lim); fr = fr + dp.reshape(n, 6); Rs, dR = mats(fr); err, sp = points(X, st, fi, uv, wt, Rs, fr, FL, rob, 4)
    if it % 9 == 8: print(it, 'miss median %.3f 90%% %.2f px' % (np.median(err), np.percentile(err, 90)), '%.0f s' % (time.time() - t0), flush=True)
for i in range(0, n, 4): print(int(IDX[i] * 3), 'yaw %.1f pitch %.1f roll %.1f at %.0f %.0f size %.3f' % (*np.degrees(fr[i, :3]), fr[i, 3], fr[i, 4], np.exp(fr[i, 5])))
st, fi, uv, home, px = gather(3, 7); wt = np.ones(len(fi)); X = start(px, home, fr, Rs); err, sp = points(X, st, fi, uv, wt, Rs, fr, FL, .5, 14); ok = (err < C.get('keep', .5)) & (sp > 7); col = np.zeros((len(home), 3), np.uint8)
for i in np.unique(home): m = home == i; col[m] = np.array(F[fid[i]])[px[m, 1], px[m, 0]]
np.savez(W + '/face_ba.npz', k=IDX, fr=fr, X=X[ok].astype(np.float32), n=Rs[home[ok], 2].astype(np.float32), col=col[ok], err=err[ok].astype(np.float32), sp=sp[ok].astype(np.float32), home=IDX[home[ok]], hair=col[ok].astype(int).sum(1) < 210, fl=FL, pm=PM); print('points', int(ok.sum()), 'of', len(ok), 'miss %.2f px spread %.0f' % (np.median(err[ok]), np.median(sp[ok])), 'box mm', (1000 * np.percentile(X[ok], [1, 99], 0)).round().tolist(), '%.0f s' % (time.time() - t0))
