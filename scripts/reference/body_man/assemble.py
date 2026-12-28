"""python assemble.py SETTINGS.json : head, clothes, arms, hands, eyes, hair -> work/game/*.npz + pictures, work/model.json, work/config.json for the project portrait export script (TP_PORTRAIT_TOOLS)
bones' weights and hands come from the donor woman's accepted game files, set into this man's stance bone by bone"""
import sys, os, json, shutil, numpy as np, cv2; from cams import nrm, tt; from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.ndimage import distance_transform_edt, gaussian_filter
S = os.environ['TP_ASSETS']; sys.path.insert(0, S + '/example_man/body'); SET = json.load(open(sys.argv[1], encoding='utf-8-sig')); G = 'work/game/'; os.makedirs(G, exist_ok=True); unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12); step = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)**2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1)); ld = lambda f: {k: v for k, v in np.load(f, allow_pickle=True).items()}
Z = json.load(open('seat.json')); R, t, sc = np.array(Z['R']), np.array(Z['t']) / 1000, Z['s']; sit = lambda p: sc * (np.asarray(p, float) - [0, 1.54948, 0]) @ R.T + t; HB = S + '/donor_woman/body/'; RM = json.load(open(HB + 'rig/model.json')); J0 = {k: np.array(v, float) for k, v in RM['joints'].items()}; O = RM['order']; PAR = RM['parent']; PAR = PAR if isinstance(PAR, dict) else {O[i]: (O[p] if isinstance(p, int) and p >= 0 else p if isinstance(p, str) else None) for i, p in enumerate(PAR)}
# ---- joints
k = SET['height'] / 1.75; J = {n: v * k + [0, 0, .005] for n, v in J0.items()}; arm = {s: ld('low/arm_%s.npz' % s) for s in 'LR'}; ax = {s: ld('fine/arm_%s.npz' % s) for s in 'LR'}; X = lambda a: np.array(a, float) / 1000
def turn(a, b): a, b = unit(a), unit(b); v = np.cross(a, b); c = a @ b; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)
hand = {}
for s, sg in (('L', 1), ('R', -1)):
    c, tn = ax[s]['cen'] / 1000, ax[s]['tn']; w = c[-1] + tn[-1] * SET['hand']['past']; ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; e = np.array([np.interp(max(ln[-1] - .232, 0), ln, c[:, i]) for i in range(3)]); J['Hand.' + s], J['Forearm.' + s] = w, e; J['UpperArm.' + s] = X([sg * 174, 1350, -4]); J['Shoulder.' + s] = X([sg * 28, 1392, -6]); d0 = J0['Middle3.' + s] - J0['Hand.' + s]; d1 = np.array(SET['hand']['way'], float) * [sg, 1, 1]; Q = turn(d0, d1); hand[s] = (Q, w, SET['hand']['scale'])
    for n in O:
        if n[-2:] == '.' + s and n[:-3] in ('Index', 'Middle', 'Ring', 'Little', 'Thumb'): J[n] = (J0[n] - J0['Hand.' + s]) @ Q.T * SET['hand']['scale'] + w
for n, v in SET['joints'].items(): J[n] = X(v)
hj = sit([[0, 1.54948, .07]])[0] - [0, .062, .092]; J['Head'] = hj; J['Neck'] = np.array([0, (hj[1] + 1.385) / 2 - .01, hj[2] - .012]); ge = {s: ld('head/globe%s.npz' % s) for s in 'LR'}
for s, sg in (('L', 1), ('R', -1)): J['Eye.' + s] = sit(ge[s]['P'].astype(float).mean(0)[None])[0] - [0, 0, .010]
# ---- the donor woman's clothes and body in this stance: only to read the bones' shares
nx = {'Shoulder': 'UpperArm', 'UpperArm': 'Forearm', 'Forearm': 'Hand', 'Thigh': 'Shin', 'Shin': 'Foot', 'Foot': 'Toes'}; M0 = {}
for n in O:
    b, s = (n.split('.') + [''])[:2]; q = nx.get(b); Rb = turn(J0[q + '.' + s] - J0[n], J[q + '.' + s] - J[n]) if q else (hand[s][0] if s and b not in ('Eye', 'Toes') else np.eye(3)); Rb = M0['Foot.' + s][:3, :3] if b == 'Toes' else Rb; m = np.eye(4); m[:3, :3] = Rb; m[:3, 3] = J[n] - Rb @ J0[n]; M0[n] = m
MM = np.stack([M0[n] for n in O]); pose = lambda d: (lambda m: np.einsum('nij,nj->ni', m[:, :3, :3], d['P'].astype(float)) + m[:, :3, 3])(np.einsum('nk,nkij->nij', d['W'].astype(float), MM[d['J'].astype(int)]))
hc, hsk = ld(HB + 'game/clothes.npz'), ld(HB + 'game/skin.npz'); nb = len(O); full = lambda d: (lambda F: (np.add.at(F, (np.repeat(np.arange(len(d['P'])), 4), d['J'].astype(int).ravel()), d['W'].astype(float).ravel()), F)[1])(np.zeros((len(d['P']), nb)))
def even(F, P, T, n):
    w, u = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].ravel(), None; m = w.max() + 1; e = w[np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])]; e = np.r_[e, e[:, ::-1]]; L = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)).tocsr(); dg = np.asarray(L.sum(1)).ravel()[:, None] + 1e-9; f = np.zeros(m, int); f[w] = np.arange(len(P)); X_ = F[f]
    for _ in range(n): X_ = .5 * X_ + .5 * (L @ X_) / dg
    return X_[w]
def four(F): o = np.argsort(-F, 1)[:, :4]; w = np.take_along_axis(F, o, 1); w = np.where(w < .01, 0, w); return o.astype(np.int64), (w / w.sum(1, keepdims=True)).astype(np.float32)
def share(P, src, k=8): sp = pose(src); d, i = cKDTree(sp).query(P, k=k); w = 1 / (d + .004)**2; w /= w.sum(1, keepdims=True); return (full(src)[i] * w[..., None]).sum(1)
ix = {n: i for i, n in enumerate(O)}
def cols(F, a, b):
    for s in 'LR': F[:, ix[b + '.' + s]] += F[:, ix[a + '.' + s]]; F[:, ix[a + '.' + s]] = 0
    return F
# ---- clothes
c = ld('low/clothes.npz'); P = c['P'] / 1000; part = c['part']; T = c['T']; vp = np.zeros(len(P), int); vp[T.ravel()] = np.repeat(part, 3); F = share(P, hc); fs = share(P, dict(P=hsk['P'], J=hsk['J'], W=hsk['W']), 4); shoe = vp == 2; F[shoe] = fs[shoe]
sh = np.isin(vp, (0, 4, 5)); Fs = F[sh].copy()
for a in ('Hand', 'Forearm'): Fs = cols(Fs, a, 'UpperArm')
leg = [ix[a + '.' + s] for a in ('Thigh', 'Shin', 'Foot', 'Toes') for s in 'LR']; Fs[:, ix['Hips']] += Fs[:, leg].sum(1) * .6; Fs[:, leg] *= .4; low_ = np.clip((P[sh][:, 1] - .97) / .06, 0, 1)[:, None]; hip = np.zeros(nb); hip[ix['Hips']] = 1; Fs = Fs * low_ + hip * (1 - low_); F[sh] = Fs
tr_ = vp == 1; Ft = F[tr_]; others = [i for i, n in enumerate(O) if n.split('.')[0] not in ('Hips', 'Thigh', 'Shin', 'Foot')]; Ft[:, ix['Hips']] += Ft[:, others].sum(1); Ft[:, others] = 0; cols(Ft, 'Foot', 'Shin'); x_ = P[tr_][:, 0]
for s, sg in (('L', 1), ('R', -1)):          # (no share of the other leg, but at the crotch)
    o_ = 'R' if s == 'L' else 'L'; far = step(sg * x_, .0, .05)
    for a in ('Thigh', 'Shin'): mv = Ft[:, ix[a + '.' + o_]] * far; Ft[:, ix[a + '.' + o_]] -= mv; Ft[:, ix[a + '.' + s]] += mv
top = step(P[tr_][:, 1], .90, .955)[:, None]; F[tr_] = Ft * (1 - top) + hip * top; F[vp == 3] = hip
for a in ('Shin', 'Thigh', 'Hips'):
    for s in 'LR':
        n = a if a == 'Hips' else a + '.' + s
        if a != 'Hips' or s == 'L': F[np.ix_(shoe, [ix[n]])] = 0
F[shoe] += 1e-9; F[shoe & (P[:, 0] > 0), ix['Foot.L']] += 1e-6; F[shoe & (P[:, 0] < 0), ix['Foot.R']] += 1e-6
col = vp == 4; F[col, ix['Head']] = 0; F[col] += 1e-9; F /= F.sum(1, keepdims=True)
for q, n in ((0, 5), (1, 5), (2, 3)): m = (part == q); u = np.unique(T[m]); re = np.full(len(P), -1); re[u] = np.arange(len(u)); F[u] = even(F[u], P[u], re[T[m]], n)
bn = np.array([0, 0, 0]); ts = cKDTree(P[vp == 0]); d, i = ts.query(P[(vp == 5) | col]); F[(vp == 5) | col] = F[vp == 0][i]          # (flaps and collar go with the shirt under them)
j, w = four(F); np.savez(G + 'clothes.npz', P=P, N=c['N'], uv=c['uv'], T=T, J=j, W=w); print('clothes', len(T))
gc_ = np.array(SET['gain']['clothes'], np.float32)
def write(n, im, size, q=90): im = cv2.resize(im, tuple(size), interpolation=cv2.INTER_AREA) if im.shape[1] != size[0] else im; cv2.imwrite(G + n, im, [1, q] if n.endswith('jpg') else [16, 9])
mp = SET['maps']; tone = lambda im, g: np.uint8(np.clip(255 * ((im.astype(np.float32) / 255)**2.2 * np.array(g, np.float32)[::-1])**(1 / 2.2) + .5, 0, 255)); write('clothes.jpg', tone(cv2.imread('tex/clothes.png'), gc_), [mp['clothes'][0]] * 2, 91); write('clothes_n.jpg', cv2.imread('tex/clothes_n.png'), [mp['clothes'][1]] * 2, 88); write('clothes_orm.jpg', cv2.imread('tex/clothes_orm.png'), [mp['clothes'][2]] * 2, 88)
# ---- skin: one picture 2048: face, mouth and hands where the donor woman's lie, his own neck, forearms
hp, hn = cv2.imread(HB + 'game/skin.png'), cv2.imread(HB + 'game/skin_n.png'); hn = cv2.resize(hn, (2048, 2048)) if hn.shape[0] != 2048 else hn; C = np.zeros((2048, 2048, 3), np.uint8); C[:] = (128, 160, 215); NM = np.zeros((2048, 2048, 3), np.uint8); NM[:] = (255, 128, 128); RO = np.full((2048, 2048), SET['rough']['skin'], np.float32); sat = lambda im, k_: np.uint8(np.clip(im.mean(2, keepdims=True) + (im - im.mean(2, keepdims=True)) * k_, 0, 255)); A = {q: [] for q in ('P', 'N', 'uv', 'T', 'J', 'W')}; keys = {}; tot = 0; span = {}
def put(n, P, N, uv, T, J_, W_, ks={}):
    global tot; span[n] = (tot, tot + len(P))
    for q, v in zip(('P', 'N', 'uv', 'T', 'J', 'W'), (P, N, uv, T + tot, J_, W_)): A[q].append(np.asarray(v))
    for a, v in ks.items(): keys.setdefault(a, []).append((tot, v))
    tot += len(P)
f = ld('head/face.npz'); fk = {a: sc * v @ R.T for a, v in f.items() if a.startswith('key_')}; FP = sit(f['P']); put('face', FP, unit(f['N'] @ R.T), f['uv'], f['T'], f['J'].astype(int), f['W'], fk); g = SET['gain']; img = cv2.imread('head/face.png').astype(np.float32); hx = np.load('head/face_tex.npz'); yy = hx['P'][..., 1] - 1.54948; img = tone(img, g['face']).astype(np.float32); img *= (1 - g['forehead'] * step(yy, .030, .055))[..., None]; C[0:1536, 0:1536] = np.uint8(np.clip(img, 0, 255))
for n, y in (('earL', 0), ('earR', 512)):
    e = ld('head/%s.npz' % n); put(n, sit(e['P']), unit(e['N'] @ R.T), e['uv'], e['T'], e['J'].astype(int), e['W']); et = np.load('head/%s_tex.npz' % n); im = tone(cv2.imread('head/%s.png' % n), g['face']).astype(np.float32); sg = 1 if n == 'earL' else -1; back = step(-et['N'][..., 2] + .35 * sg * -et['N'][..., 0] * 0, .05, .75); back = gaussian_filter(back, 3); l = im.mean(2, keepdims=True); im = im * (1 - back[..., None] * np.array([.20, .27, .30])[::-1][None, None] * 1.) ; im = im * (1 - .18 * back[..., None]) + l * .18 * back[..., None] * .8; C[y:y + 512, 1536:2048] = np.uint8(np.clip(im, 0, 255))
C[1280:1536, 1536:2048] = hp[1280:1536, 1536:2048]; NM[1280:1536, 1536:2048] = hn[1280:1536, 1536:2048]
nk = ld('head/neck.npz'); NP = sit(nk['P']); hd = pose(hsk); near = (hsk['uv'][:, 1] * 2048 < 1984) & (hsk['P'][:, 1] > 1.2); Fn = np.zeros((len(NP), nb)); y = NP[:, 1]; hw = step(y, J['Neck'][1] + .005, J['Head'][1] + .035); cw = 1 - step(y, 1.352, J['Neck'][1] - .005); Fn[:, ix['Head']] = hw; Fn[:, ix['UpperChest']] = cw * (1 - hw); Fn[:, ix['Neck']] = (1 - cw) * (1 - hw); j, w = four(Fn); d, i = cKDTree(FP).query(NP, k=6); wj = 1 / (d + .001); wj /= wj.sum(1, keepdims=True); jk = (fk['key_jawOpen'][i] * wj[..., None]).sum(1) * (1 - step(d[:, 0], .008, .04))[:, None]; put('neck', NP, unit(nk['N'] @ R.T), nk['uv'] * [896 / 2048, 446 / 2048] + [640 / 2048, 1537 / 2048], nk['T'], j, w, dict(key_jawOpen=jk))
C[1536:1984, 640:1536] = cv2.resize(tone(cv2.imread(S + '/example_man/best/r2/img/Skin_Neck.png'), np.array(g['face']) * g['neck']), (896, 448), interpolation=cv2.INTER_AREA)
u = hsk['uv'] * 2048; hm = ((u >= [-1, 1535]) & (u <= [641, 2049])).all(1) & (hsk['P'][:, 1] < 1.2) & (abs(hsk['P'][:, 0]) > .25); hT = hsk['T'][hm[hsk['T']].all(1)].astype(np.int64); wristcol = []
for q, (s, sg) in enumerate((('L', 1), ('R', -1))):
    Q, w_, k_ = hand[s]; tt_ = hT[(hsk['P'][hT][:, :, 0] * sg > 0).all(1)]; i = np.unique(tt_); re = np.full(len(hsk['P']), -1); re[i] = np.arange(len(i)); hP = (hsk['P'][i].astype(float) - J0['Hand.' + s]) @ Q.T * k_ + w_; hN = unit(hsk['N'][i] @ Q.T); tn = ax[s]['tn'][-1]; al = (hP - w_) @ tn; keep = (al > -.040)[re[tt_]].all(1); tt_ = re[tt_][keep]; i2 = np.unique(tt_); r2 = np.full(len(hP), -1); r2[i2] = np.arange(len(i2)); hj_, hw_ = hsk['J'][i][i2].astype(int), hsk['W'][i][i2]
    # forearm: carried up into the sleeve, its last rings led onto the hand's own wrist
    a = arm[s]; r_, n = int(a['rows']), int(a['n']); gP = a['P'].reshape(r_, n + 1, 3) / 1000; uv = a['uv'].reshape(r_, n + 1, 2); cen = ax[s]['cen'] / 1000; tk = ax[s]['tn']; al_ = al; up = np.stack([cen[0] - tk[0] * h + (gP[0] - cen[0]) * f_ for h, f_ in ((.070, .80), (.035, .90))]); gP = np.r_[up, gP]; uv = np.r_[np.stack([uv[0] + [0, .010], uv[0] + [0, .004]]), uv]; cen = np.r_[[cen[0] - tk[0] * .070, cen[0] - tk[0] * .035], cen]; tk = np.r_[tk[:1], tk[:1], tk]
    at_ = np.array([(cc_ - w_) @ tn for cc_ in cen]); gone = at_ > -.024; gP, uv, cen, tk, at_ = gP[~gone], uv[~gone], cen[~gone], tk[~gone], at_[~gone]
    def rim(a0, way):          # the hand mesh cut across at a0: distance from the axis by direction
        b = hP - w_; m = abs(b @ tn - a0) < .009; q_ = b[m] - np.outer(b[m] @ tn, tn); c_ = (q_.min(0) + q_.max(0)) / 2; q_ = q_ - c_; dd = unit(way); cs = unit(q_) @ dd.T; o = np.argsort(-cs, 0)[:4]; return c_ + w_ + tn * a0, np.linalg.norm(q_, axis=1)[o].mean(0)
    lead = np.array([-.024]); wy = gP[-1] - cen[-1]; wy = wy - np.outer(wy @ tn, tn); cR, rr = rim(-.024, wy); ring = cR + unit(wy) * (rr[:, None] + .0002); gP = np.r_[gP, ring[None], (ring + tn * .016 - unit(wy) * .0030)[None]]; uv = np.r_[uv, uv[-1:] * [1, 0] + [0, .985], uv[-1:] * [1, 0] + [0, .999]]
    for b in range(1, 8): h = (8 - b) / 8; idx = len(gP) - 2 - b; dl = ring - gP[-1 - 1] * 0 - (cR + (gP[len(gP) - 2 - 1] - cen[-1])); gP[idx] += dl * step(np.array(h), 0, 1)
    m_ = len(gP); aP = gP.reshape(-1, 3); aT = np.array([t_ for r in range(m_ - 1) for c_ in range(n) for t_ in ([r * (n + 1) + c_, r * (n + 1) + c_ + 1, (r + 1) * (n + 1) + c_], [r * (n + 1) + c_ + 1, (r + 1) * (n + 1) + c_ + 1, (r + 1) * (n + 1) + c_])]); aN = nrm(aP, aT); cc_ = np.repeat(gP.mean(1), n + 1, 0); aT = aT if (aN * (aP - cc_)).sum(1).mean() > 0 else aT[:, ::-1]; aN = nrm(aP, aT).reshape(m_, n + 1, 3); aN[:, 0] = aN[:, -1] = unit(aN[:, 0] + aN[:, -1]); aN = aN.reshape(-1, 3); hP2 = hP[i2]; al2 = (hP2 - w_) @ tn; rd = hP2 - w_ - np.outer(al2, tn); hP2 = hP2 - unit(rd) * (.0035 * step(-al2, .0245, .031))[:, None]; bl = step(-(hP2 - w_) @ tn, .010, .024)[:, None]; dn, kn = cKDTree(aP).query(hP2, k=4); hN2 = unit(hN[i2] * (1 - bl) + unit(aN[kn].mean(1)) * bl)
    e = J['Forearm.' + s]; along = (aP - e) @ unit(w_ - e); fw = step(along, -.035, .040); hw2 = step((aP - w_) @ tn, -.05, .02) * 0; Fa = np.zeros((len(aP), nb)); Fa[:, ix['UpperArm.' + s]] = 1 - fw; Fa[:, ix['Forearm.' + s]] = fw; kd = cKDTree(hP2).query(aP[-2 * (n + 1):])[1]; Fh = full(dict(P=hP2, J=hj_, W=hw_)); Fa[-2 * (n + 1):] = Fh[kd]; j, w = four(Fa); put('arm' + s, aP, aN, uv.reshape(-1, 2) * [254 / 2048, 510 / 2048] + [(1537 + 256 * q) / 2048, 1537 / 2048], aT, j, w)
    put('hand' + s, hP2, hN2, hsk['uv'][i][i2], r2[tt_], hj_, hw_); im = tone(cv2.imread('tex/arm_%s.png' % s), np.array(g['arm'])); C[1536:2048, 1536 + 256 * q:1792 + 256 * q] = im; wristcol.append(np.median(im[300:470].reshape(-1, 3), 0))
hq = hp[1536:2048, 0:640].astype(np.float32); wc = np.mean(wristcol, 0); md = np.median(hq[60:440, 60:560].reshape(-1, 3), 0); hq = np.clip(255 * ((hq / 255)**2.2 * ((wc / md)**2.2 * SET['gain']['hand']))**(1 / 2.2), 0, 255); hq = hq.astype(np.float32); hx_, hw__ = np.zeros((512, 640), np.float32), None
for s in 'LR':
    a_, b_ = span['hand' + s]; q_ = [np.concatenate(A[q]) for q in ('P', 'uv')]; tq = np.concatenate(A['T']); tq = tq[(tq[:, 0] >= a_) & (tq[:, 0] < b_)]; al_ = -((q_[0] - hand[s][1]) @ ax[s]['tn'][-1]); kk_ = step(al_, -.004, .022); uvq = q_[1] * 2048 - [0, 1536]; _, jq, e1_, e2_ = tt.raster(uvq[:, 0] - .5, uvq[:, 1] - .5, np.ones(len(uvq)), tq, 640, 512, False); mq = jq >= 0; tz = tq[jq[mq]]; hx_[mq] = np.maximum(hx_[mq], kk_[tz[:, 0]] * (1 - e1_[mq] - e2_[mq]) + kk_[tz[:, 1]] * e1_[mq] + kk_[tz[:, 2]] * e2_[mq])
hx_ = gaussian_filter(cv2.dilate(hx_, np.ones((5, 5))), 1.5)[..., None]; hq = hq * (1 - hx_) + wc * hx_; ry = step(np.arange(512.), 380, 480)[:, None, None]
for q in (0, 1): C[1536:2048, 1536 + 256 * q:1792 + 256 * q] = np.uint8(C[1536:2048, 1536 + 256 * q:1792 + 256 * q] * (1 - ry) + wc * ry)
C[1536:2048, 0:640] = np.uint8(hq); NM[1536:2048, 0:640] = hn[1536:2048, 0:640]; print('hand', md[::-1], '-> wrist', wc[::-1].round())
P, N, uv, T, j, w = (np.concatenate(A[q]) for q in ('P', 'N', 'uv', 'T', 'J', 'W')); K = {}
for a, l in keys.items():
    v = np.zeros((len(P), 3), np.float32)
    for o, q in l: v[o:o + len(q)] = q
    K[a] = v
json.dump([1536, 1280, 512, 256, len(P)], open(G + 'skin_fixed.json', 'w'))
# normals of the dense head over the light one
_, jj, b1, b2 = tt.raster(uv[:, 0] * 2048 - .5, uv[:, 1] * 2048 - .5, np.ones(len(uv)), T, 2048, 2048, False); m = jj >= 0
def tangent(sel, Nf, lum, amount):
    t_ = T[jj[sel]]; a, b = b1[sel][:, None], b2[sel][:, None]; Nx = unit(N[t_[:, 0]] * (1 - a - b) + N[t_[:, 1]] * a + N[t_[:, 2]] * b); e1, e2 = P[t_[:, 1]] - P[t_[:, 0]], P[t_[:, 2]] - P[t_[:, 0]]; d1, d2 = uv[t_[:, 1]] - uv[t_[:, 0]], uv[t_[:, 2]] - uv[t_[:, 0]]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; det = np.where(abs(det) < 1e-14, 1e-14, det)[:, None]; tu = unit((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det); tv = unit((e2 * d1[:, :1] - e1 * d2[:, :1]) / det); tu = unit(tu - Nx * (tu * Nx).sum(1, keepdims=True)); tv = tv - Nx * (tv * Nx).sum(1, keepdims=True); tv = unit(tv - tu * (tv * tu).sum(1, keepdims=True)); Nf = Nx if Nf is None else Nf; D = np.stack([(Nf * tu).sum(1), -(Nf * tv).sum(1), np.maximum((Nf * Nx).sum(1), .35)], 1); D[:, :2] /= D[:, 2:]; gx, gy = lum; D[:, 0] -= gx[sel] * amount; D[:, 1] += gy[sel] * amount; D[:, 2] = 1; D[:, :2] = np.clip(D[:, :2], -.8, .8); return np.uint8((unit(D)[:, ::-1] * .5 + .5) * 255 + .5)
l = np.log(C.astype(np.float32).mean(2) + 8); hh = gaussian_filter(l, .8) - gaussian_filter(l, 5.); lum = (cv2.Sobel(hh, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(hh, cv2.CV_32F, 0, 1, ksize=3) / 8); fa = np.zeros((2048, 2048), bool)
for n, (x, y, s_) in dict(face=(0, 0, 1536), earL=(1536, 0, 512), earR=(1536, 512, 512)).items():
    e = np.load('head/%s_tex.npz' % n); a, b = span[n]; r = np.zeros_like(m); r[y:y + s_, x:x + s_] = True; r &= m; r &= np.where(m, (T[np.maximum(jj, 0)][..., 0] >= a) & (T[np.maximum(jj, 0)][..., 0] < b), False); q = np.zeros((2048, 2048, 3), np.float32); q[y:y + s_, x:x + s_] = e['N']; NM[r] = tangent(r, unit(q[r] @ R.T), lum, .8); fa |= r
r = m.copy(); r[:1536] = False; r[:, :640] = False; NM[r] = tangent(r, None, lum, .9); im = distance_transform_edt(~m, return_distances=False, return_indices=True); NM = NM[im[0], im[1]]
from bake_shade import shade; ho = ld('head/hair.npz'); OP = np.r_[P, sit(ho['P']), ld(G + 'clothes.npz')['P']] * 1000; OT = np.r_[T, ho['T'] + len(P), ld(G + 'clothes.npz')['T'] + len(P) + len(ho['P'])].astype(np.int64); ao = shade(P * 1000, N, OP, OT); mo = slice(*span['face']); ao[(uv[:, 1] * 2048 >= 1279) & (uv[:, 1] * 2048 <= 1537) & (uv[:, 0] * 2048 > 1535)] = .6; ids = np.zeros((2048, 2048), np.float32); t_ = T[np.maximum(jj, 0)]; ids = np.where(m, ao[t_[..., 0]] * (1 - b1 - b2) + ao[t_[..., 1]] * b1 + ao[t_[..., 2]] * b2, 0); ids = gaussian_filter(ids[im[0], im[1]], 2.); dk = 1 - step(gaussian_filter(C.astype(np.float32).mean(2), 3), 45, 95); dk[1024:] = 0; RO = RO * (1 - dk) + dk; ids = ids * (1 - .75 * dk); orm = np.dstack([np.zeros((2048, 2048)), RO * 255, np.clip(ids, 0, 1) * 255]).astype(np.uint8)
C = sat(C.astype(np.float32), SET['gain'].get('saturation', 1.)); np.savez(G + 'skin.npz', P=P, N=N, uv=uv, T=T, J=j, W=w, **K); write('skin.jpg', C, [mp['skin'][0]] * 2, 90); write('skin_n.jpg', NM, [mp['skin'][1]] * 2, 88); write('skin_orm.jpg', orm, [mp['skin'][2]] * 2, 88); print('skin', len(T), {n: b - a for n, (a, b) in span.items()})
# ---- eyes
ep = cv2.imread(HB + 'game/eyes.png', -1); E = {q: [] for q in ('P', 'N', 'uv', 'T', 'J', 'W')}; o = 0; ek = {}
for s, x in (('L', 512), ('R', 0)): q = ge[s]; im = tone(cv2.resize(cv2.imread(S + '/example_man/best/r2/img/Face_Globe_%s.png' % s), (512, 512), interpolation=cv2.INTER_AREA), g['eyes']); ep[0:512, x:x + 512, :3] = im; ep[0:512, x:x + 512, 3] = 255; [E[a].append(v) for a, v in zip(('P', 'N', 'uv', 'T', 'J', 'W'), (sit(q['P']), unit(q['N'] @ R.T), (q['uv'] * [510, 510] + [x + 1, 1]) / 1024, q['T'] + o, np.tile([ix['Eye.' + s], 0, 0, 0], (len(q['P']), 1)), np.tile([1., 0, 0, 0], (len(q['P']), 1))))]; o += len(q['P'])
q = ld('head/lash.npz'); n0 = o; [E[a].append(v) for a, v in zip(('P', 'N', 'uv', 'T', 'J', 'W'), (sit(q['P']), unit(q['N'] @ R.T), q['uv'], q['T'] + o, q['J'].astype(int), q['W']))]; E = {a: np.concatenate(v) for a, v in E.items()}
for a in q:
    if a.startswith('key_'): v = np.zeros((len(E['P']), 3), np.float32); v[n0:] = sc * q[a] @ R.T; ek[a] = v
np.savez(G + 'eyes.npz', **E, **ek); ep = cv2.resize(ep, (512, 512), interpolation=cv2.INTER_AREA); cv2.imwrite(G + 'eyes_use.png', ep); eo = np.zeros((128, 128, 3), np.uint8); eo[...] = (0, int(.75 * 255), 230); eo[:64] = (0, int(.22 * 255), 230); cv2.imwrite(G + 'eyes_orm.jpg', eo)
# ---- hair
from hair_touch import touched; h, hi, hnm = touched(ld('head/hair.npz'), sit, R, SET['hair']); far = ld('head/hair_far0.npz'); keep_ = far['T'][:1300]; keep_ = np.r_[keep_, far['T'][1300:][::11]]; hh_ = lambda q, T_: dict(P=sit(q['P']), N=unit(q['N'] @ R.T), uv=q['uv'], T=T_, J=np.tile([ix['Head'], 0, 0, 0], (len(q['P']), 1)), W=np.tile([1., 0, 0, 0], (len(q['P']), 1)))
np.savez(G + 'hair.npz', **hh_(h, h['T'])); u = np.unique(keep_); re = np.full(len(far['P']), -1); re[u] = np.arange(len(u)); np.savez(G + 'hair_far.npz', **hh_({k_: far[k_][u] for k_ in ('P', 'N', 'uv')}, re[keep_])); from PIL import Image
hi = cv2.resize(hi, tuple(mp['hair'][0]), interpolation=cv2.INTER_AREA); a_ = hi[..., 3]; hi[..., :3] = tone(hi[..., :3], g['hair']); ii = distance_transform_edt(a_ < 12, return_distances=False, return_indices=True); hi[..., :3] = hi[..., :3][ii[0], ii[1]]; hi[..., :3] = np.where((a_ < 1)[..., None], (22, 22, 24), hi[..., :3]); Image.fromarray(cv2.cvtColor(hi, cv2.COLOR_BGRA2RGBA)).quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(G + 'hair_use.png', optimize=True) if SET['hair'].get('palette') else cv2.imwrite(G + 'hair_use.png', hi, [16, 9]); cv2.imwrite(G + 'hair_n.jpg', cv2.resize(hnm, tuple(mp['hair'][1]), interpolation=cv2.INTER_AREA), [1, 86]); cv2.imwrite(G + 'hair_orm.jpg', np.full((64, 64, 3), (0, int(SET['rough']['hair'] * 255), 235), np.uint8)); print('hair', len(h['T']))
json.dump(dict(joints={n: v.tolist() for n, v in J.items()}, order=O, parent=RM['parent']), open('work/model.json', 'w')); json.dump(dict(name=SET['name'], height=SET['height'], fine_height=SET['height'], materials=SET['materials'], far=SET['far'], quality={}), open('work/config.json', 'w'), indent=1); print('total', sum(len(np.load(G + n + '.npz')['T']) for n in ('skin', 'eyes', 'clothes', 'hair')))
