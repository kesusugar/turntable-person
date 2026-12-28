"""the fringe: every third wide lock over the forehead taken out, fine single strands of uneven length hung instead"""
import numpy as np, cv2; S = os.environ['TP_ASSETS']
def touched(h, sit, R, C):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    im, nm = cv2.imread(S + '/example_man/best/r2/img/Hair.png', -1), cv2.imread(S + '/example_man/best/r2/img/Hair_n.png'); P, N, uv, T = h['P'].astype(float), h['N'], h['uv'], h['T'].astype(np.int64); n = len(P); _, l = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), directed=False); rs = np.random.RandomState(4); y = P[:, 1] - 1.54948; cnt = np.bincount(l); drop = []; tips = []
    for c in np.unique(l[T[:, 0]]):
        if cnt[c] > 200: continue
        m = l == c; lo = np.flatnonzero(m)[np.argmin(y[m])]
        if P[lo, 2] > .062 and .018 < y[lo] < .066: tips.append((c, lo))
    order = sorted(tips, key=lambda q: P[q[1], 0]); drop = [c for i, (c, _) in enumerate(order) if i % 3 == 1]; print('locks over the brow', len(order), 'taken out', len(drop)); T = T[~np.isin(l[T[:, 0]], drop)]; dark = np.argwhere(im[200:500, 1200:1900, 3] > 250)[0] + [200, 1200]; u0 = np.array([dark[1] / im.shape[1], dark[0] / im.shape[0]]); V, Nn, U, F = [], [], [], []; o = n; lows = np.array([P[q[1]] for q in order])
    for i in range(C['strands']):
        a = lows[rs.randint(len(lows))] + [rs.normal(0, .003), 0, .0012]; a[1] = 1.54948 + rs.uniform(.060, .070); ln = rs.uniform(.014, .036); lean = rs.normal(0, .10) + a[0] * 5; w = rs.uniform(.00038, .0006); k = 6; s = np.linspace(0, 1, k); cx = a + np.stack([lean * ln * s + rs.normal(0, .0022) * s * s, -ln * s, -.0012 * s * s * (ln / .03)], 1); wd = w * (1 - s * .85); L_, R_ = cx - np.stack([wd, 0 * s, 0 * s], 1), cx + np.stack([wd, 0 * s, 0 * s], 1); q = np.stack([L_, R_], 1).reshape(-1, 3); V.append(q); Nn.append(np.tile([0, .15, .99], (2 * k, 1))); U.append(np.tile(u0, (2 * k, 1))); F += [t for r in range(k - 1) for t in ([o + 2 * r, o + 2 * r + 2, o + 2 * r + 1], [o + 2 * r + 1, o + 2 * r + 2, o + 2 * r + 3])]; o += 2 * k
    return dict(P=np.concatenate([P] + V), N=np.concatenate([N] + Nn), uv=np.concatenate([uv] + U), T=np.r_[T, np.array(F)]), im, nm
