"""Paints one outfit's atlas from its four drawings. paint.py female_casual [size]"""

import sys, json, numpy as np, cv2, os

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.overlay import fg, VIEWS
from tools.viewmap import lab, materials, nearest_fill
from tools import project
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates, gaussian_filter

name = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
H = project.body(name)['height']
PX = 923.0
Y0 = 973.5
CX = 511.5
P = project.paint(name)
RAMPS = list(P['ramps'])
d = np.load(f'work/body/{name}.npz')
V = d['V']
Fi, Fn, uv = d['Fi'], d['Fn'], d['uv']
st = np.r_[0, np.cumsum(Fn)[:-1]]
T = []
TL = []
TF = []
for f, (a, k) in enumerate(zip(st, Fn)):
    for q in range(1, k - 1):
        T.append((Fi[a], Fi[a + q], Fi[a + q + 1]))
        TL.append((a, a + q, a + q + 1))
        TF.append(f)
T, TL, TF = np.array(T), np.array(TL), np.array(TF)
fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
vn = np.zeros_like(V)
np.add.at(vn, T.ravel(), np.repeat(fn, 3, 0))
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
from tools.raster import raster

P2 = np.stack([uv[TL][..., 0] * N, (1 - uv[TL][..., 1]) * N], -1)
I, B, _ = raster(P2, (N, N))
on = I >= 0
ti = I[on]
bb = B[on][:, :, None]
pos = (V[T[ti]] * bb).sum(1)
nrm = (vn[T[ti]] * bb).sum(1)
nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
tl = d['lab'][TF[ti]]
ishead = d['isheadF'][TF[ti]]
# Which drawing a texel reads follows its place around the limb, not every bump of the surface, so the seams between drawings are straight.
grp = np.array([l[:3] + (l[-1] if l[:3] in ('leg', 'boo', 'sol', 'arm') else '') for l in tl.astype(str)])
sel = nrm.copy()
for g_ in np.unique(grp):
    if g_.startswith(('hea', 'fac', 'han', 'sol')):
        continue
    m = np.nonzero(grp == g_)[0]
    ax = 0 if g_.startswith('arm') else 1
    o = [k for k in (0, 1, 2) if k != ax]
    k = np.floor(pos[m, ax] / 0.02).astype(int)
    u, ii = np.unique(k, return_inverse=True)
    ce = np.zeros((len(u), 2))
    ha = np.zeros((len(u), 2))
    for q in range(2):
        lo_ = np.full(len(u), 9.0)
        hi_ = np.full(len(u), -9.0)
        np.minimum.at(lo_, ii, pos[m, o[q]])
        np.maximum.at(hi_, ii, pos[m, o[q]])
        ce[:, q], ha[:, q] = (lo_ + hi_) / 2, np.maximum((hi_ - lo_) / 2, 0.02)
    if g_ == 'tor':
        ce[:, 0] = 0
    yy = (u + 0.5) * 0.02
    r = np.stack([(pos[m, o[q]] - np.interp(pos[m, ax], yy, ce[:, q])) / np.interp(pos[m, ax], yy, ha[:, q]) ** 2 for q in range(2)], 1)
    r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-9
    t = np.zeros((len(m), 3))
    t[:, o] = r
    t = 0.75 * t + 0.25 * nrm[m]
    sel[m] = t / np.linalg.norm(t, axis=1, keepdims=True)
SIDE = P.get('side_weight', 1.0)
TNAME = next((k for k, q in P.get('accents', {}).items() if q.get('traced')), None)
TRACED = list(P['accents']).index(TNAME) if TNAME else None
JOIN = P['accents'][TNAME].get('thigh_join') if TNAME else None
DIRS = {'front': (0, 0, 1), 'back': (0, 0, -1), 'left_side': (1, 0, 0), 'right_side': (-1, 0, 0)}


def sdf(m):
    return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)


def warp(meshmask, drawn):
    """The smooth displacement, found at half size: it holds no detail finer than its own blur, and the search is four times shorter."""
    half = lambda m: (cv2.resize(m.astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    ux, uy, _ = warp_at(half(meshmask), half(drawn), sig=4.5, clip=7, blur=0.5)
    up = lambda u: cv2.resize(u, meshmask.shape[::-1], interpolation=cv2.INTER_CUBIC) * 2
    return warp_at(meshmask, drawn, it=40, start=(up(ux), up(uy)))


def warp_at(meshmask, drawn, it=400, sig=9.0, clip=14, blur=1.0, start=None):
    """Smooth displacement that takes mesh pixels to the drawing's pixels."""
    A, D = np.clip(sdf(meshmask), -clip, clip), np.clip(sdf(drawn), -clip, clip)
    D = gaussian_filter(D, blur)
    A = gaussian_filter(A, blur)
    gy, gx = np.gradient(D)
    h, w = A.shape
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    ux, uy = start or (np.zeros_like(A), np.zeros_like(A))
    for _ in range(it):
        mx, my = (X + ux).astype(np.float32), (Y + uy).astype(np.float32)
        d_ = cv2.remap(D.astype(np.float32), mx, my, cv2.INTER_LINEAR)
        g1 = cv2.remap(gx.astype(np.float32), mx, my, cv2.INTER_LINEAR)
        g2 = cv2.remap(gy.astype(np.float32), mx, my, cv2.INTER_LINEAR)
        e = A - d_
        q = g1 * g1 + g2 * g2 + 0.2
        ux = cv2.GaussianBlur((ux + e * g1 / q).astype(np.float32), (0, 0), sig)
        uy = cv2.GaussianBlur((uy + e * g2 / q).astype(np.float32), (0, 0), sig)
    mx, my = (X + ux).astype(np.float32), (Y + uy).astype(np.float32)
    d_ = cv2.remap(drawn.astype(np.float32), mx, my, cv2.INTER_LINEAR) > 0.5
    m = meshmask > 0
    return ux, uy, (m & d_).sum() / (m | d_).sum()


from concurrent.futures import ThreadPoolExecutor


def thin(m):
    """Zhang-Suen thinning: the middle of every stroke."""
    m = np.pad(m.astype(np.uint8), 1)
    while True:
        n0 = m.sum()
        for k in (0, 1):
            p = [np.roll(m, s_, (0, 1)) for s_ in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            b = sum(p)
            a = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            c1 = (p[0] * p[2] * p[4] == 0) & (p[2] * p[4] * p[6] == 0) if k == 0 else (p[0] * p[2] * p[6] == 0) & (p[0] * p[4] * p[6] == 0)
            m = np.where((m == 1) & (b >= 2) & (b <= 6) & (a == 1) & c1, 0, m).astype(np.uint8)
        if m.sum() == n0:
            return m[1:-1, 1:-1]


def stroke(org, q, vis):
    """How deep a texel lies inside a stroke, 0..1, with the stroke as wide on the surface as in the drawing, also where the surface turns away."""
    S = 3
    big = cv2.resize(org.astype(np.float32), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC) > 0.5
    big = cv2.morphologyEx(big.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * S + 1, 4 * S + 1))) > 0
    mid = thin(big)
    half = cv2.distanceTransform(big.astype(np.uint8), cv2.DIST_L2, 5)
    if not mid.any():
        return np.zeros(len(vis))
    y, x = np.nonzero(mid)
    half = half[y, x]
    P_ = np.c_[x, y].astype(float)
    nb = lambda k: cKDTree(P_).query(P_, k=min(k, len(P_)))[1]
    keep = half >= 0.8 * np.median(half[nb(25)], 1)
    P_, half = P_[keep], half[keep]
    i = nb(15)
    near = np.linalg.norm(P_[i] - P_[:, None], axis=2) < 9
    P_, half = (
        (P_[i] * near[..., None]).sum(1) / near.sum(1)[:, None],
        np.minimum((half[i] * near).sum(1) / near.sum(1) * H / PX / S, JOIN['width'] / 2),
    )
    # the middle line laid on the body, then plain distances in space
    p = np.c_[(q[1] + 0.5) * S - 0.5, (q[0] + 0.5) * S - 0.5]
    d_, i = cKDTree(p[vis]).query(P_, workers=4)
    ok = d_ < 1.5 * S
    X = pos[vis][i[ok]]
    half = half[ok]
    if not len(X):
        return np.zeros(len(p))
    # evened out along the line; then the distance across it, so uneven spacing of the points does not show
    i = cKDTree(X).query(X, k=min(33, len(X)))[1]
    near = (np.linalg.norm(X[i] - X[:, None], axis=2) < 0.009)[..., None]
    X = (X[i] * near).sum(1) / near.sum(1)
    e = (X[i] - X[:, None]) * near
    t = np.linalg.eigh(np.einsum('nki,nkj->nij', e, e))[1][..., 2]
    d_, i = cKDTree(X).query(pos, distance_upper_bound=0.012, workers=4)
    o = np.zeros(len(p))
    ok = np.isfinite(d_)
    i = i[ok]
    g = pos[ok] - X[i]
    a = (g * t[i]).sum(1)
    d_ = np.hypot(np.linalg.norm(g - a[:, None] * t[i], axis=1), np.maximum(np.abs(a) - 0.003, 0))
    o[ok] = np.clip((half[i] - d_) / 0.0009 + 0.5, 0, 1)
    return o


def along(im, reach=7, it=2):
    """Averages a line map along its own direction, so traced lines come out even."""
    im = im.astype(np.float32)
    h, w = im.shape
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    g = cv2.GaussianBlur(im, (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, 5, 1, 0), cv2.Sobel(g, 5, 0, 1)
    J = [cv2.GaussianBlur(a, (0, 0), 3.5) for a in (gx * gx, gx * gy, gy * gy)]
    th = 0.5 * np.arctan2(2 * J[1], J[0] - J[2]) + np.pi / 2
    c, s_ = np.cos(th).astype(np.float32), np.sin(th).astype(np.float32)
    o = im
    for _ in range(it):
        o = sum(cv2.remap(o, X + c * t, Y + s_ * t, cv2.INTER_LINEAR) for t in range(-reach, reach + 1)) / (2 * reach + 1)
    # even width: compare with the strongest value across the line
    top = cv2.dilate(o, np.ones((7, 7)))
    return np.where(top > 0.22, o / np.maximum(top, 1e-6), 0) * np.clip(top / 0.30, 0, 1)


def view(v):
    img = cv2.imread(project.ref(name, v))
    L, m, ins = materials(img, P, PX, Y0, H)
    f = fg(img)
    x, y = VIEWS[v](V)
    c = PX / H
    best = None
    pt = np.stack([CX + c * x, Y0 - c * y], -1)
    S = 2
    z = V @ np.array(DIRS[v], float)
    Iz, _, Z = raster(pt[T] * S, (1024 * S, 1024 * S), depth=z[T])
    sil = cv2.resize((Iz >= 0).astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_AREA)
    armT = (np.abs(V[T][..., 0]).min(1) > 0.19) & (V[T][..., 1].min(1) > 1.3)
    Ia, _, _ = raster(pt[T[armT]] * S, (1024 * S, 1024 * S))
    armm = cv2.dilate((Ia >= 0).astype(np.uint8), np.ones((17, 17)))
    # horizontal offset that fits best, then the smooth warp
    b = max((((np.roll(sil, k, 1) & f).sum() / ((np.roll(sil, k, 1) | f).sum())), k) for k in range(-14, 15))
    ux, uy, iou = warp(np.roll(sil, b[1], 1), f)
    (Lf,) = nearest_fill(ins, [L])
    okm = ins & (m >= 0)
    (mf,) = nearest_fill(okm, [m])
    lb = lab(img)
    a_, b_ = lb[..., 1], lb[..., 2]
    acc = [
        np.clip((a_ * q['axis'][0] + b_ * q['axis'][1]) / q['full'], 0, 1.3) * (Lf > q.get('min_light', -1))
        for q in P.get('accents', {}).values()
    ]
    skinm = mf == 0
    near_skin = cv2.dilate(skinm.astype(np.uint8), np.ones((9, 9))) > 0
    for k_, q in enumerate(P.get('accents', {}).values()):
        acc[k_][near_skin if q.get('traced') else skinm] = 0
    org = acc.pop(TRACED) if TRACED is not None else None
    if org is not None:
        thin = (cv2.dilate((org > 0.16).astype(np.uint8), np.ones((3, 3))) > 0) & ins
        Lf = Lf.copy()
        Lf[thin & (L > 7)] = 20.0
        org = along(org)
        (org,) = nearest_fill(ins, [org])
    acc = nearest_fill(ins, acc) if acc else []
    # The drawings repeat a line that several of them can see. Each line is read from one drawing: these boxes (metres; sideways from the middle, or towards her front in a side view) belong to another.
    yy, xx = np.mgrid[0:1024, 0:1024]
    u_ = (xx - CX) / c
    u_ = np.abs(u_) if v in ('front', 'back') else (-u_ if v == 'left_side' else u_)
    h_ = (Y0 - yy) / c
    for x0, x1, y0_, y1_ in P['accents'][TNAME].get('drawn_elsewhere', {}).get('side' if 'side' in v else v, []) if org is not None else []:
        org = np.where((u_ >= x0) & (u_ < x1) & (h_ >= y0_) & (h_ < y1_), 0, org)
    # depth steps: no texel close to one may read this view
    zz = np.where(Iz >= 0, Z, -3).astype(np.float32)
    k = np.ones((7, 7))
    far = cv2.dilate(zz, k) - cv2.erode(np.where(Iz >= 0, Z, 3).astype(np.float32), k)
    front = cv2.dilate(zz, np.ones((11, 11)))  # nearest surface in a small window
    px = CX + c * VIEWS[v](pos)[0]
    py = Y0 - c * pos[:, 1]
    zi = pos @ np.array(DIRS[v], float)
    fz = map_coordinates(front, [py * S, px * S], order=0)
    vis = (fz - zi) < 0.022
    px = px + b[1]
    px, py = px + map_coordinates(ux, [py, px], order=1), py + map_coordinates(uy, [py, px], order=1)
    q = [py - 0.5, px - 0.5]
    smp = lambda im, s=0.55: map_coordinates(gaussian_filter(im.astype(np.float32), s), q, order=3, mode='nearest')
    w = np.clip(sel @ np.array(DIRS[v], float), 0, 1) ** 3 * vis * (nrm @ np.array(DIRS[v], float) > -0.05) * (SIDE if 'side' in v else 1.0)
    if 'side' in v:
        w = (
            w
            * ((np.abs(pos[:, 0]) < 0.215) | (pos[:, 1] < 1.2))
            * (map_coordinates(armm, [(Y0 - c * pos[:, 1]) * S, (CX + c * VIEWS[v](pos)[0]) * S], order=0) == 0)
        )
    oh = np.stack([smp(mf == k_, 1.2) for k_ in range(len(RAMPS))], -1)
    r = dict(
        w=w,
        see=vis * np.clip((sel @ np.array(DIRS[v], float) - 0.04) / 0.12, 0, 1),
        L=smp(Lf),
        oh=oh,
        acc=np.stack([smp(a, 0.6) for a in acc], -1) if acc else np.zeros((len(px), 0)),
        org=smp(org, 0.5) if org is not None else 0 * px,
        line=stroke(org, q, vis) if JOIN else 0,
    )
    print(name, v, 'offset', b[1], 'overlap before %.3f after warp %.3f' % (b[0], iou))
    return r


with ThreadPoolExecutor(4) as ex:
    R = dict(zip(DIRS, ex.map(view, DIRS)))
W = np.stack([R[v]['w'] for v in DIRS], 1)
mx = W.max(1)
seen = mx > 0.02
Wn = (W / (mx[:, None] + 1e-9)) ** 6
Wn /= Wn.sum(1, keepdims=True) + 1e-9


def mix(k):
    a = np.stack([R[v][k] for v in DIRS], 1)
    return (a * (Wn if a.ndim == 2 else Wn[..., None])).sum(1)


Lx, oh, org, acc = mix('L'), mix('oh'), mix('org'), mix('acc')
# unseen texels take the nearest seen one in space (positions stretched by normal so inner thighs do not read the outside)
sub = np.nonzero(seen)[0][::3]
kd = cKDTree(np.c_[pos[sub], nrm[sub] * 0.02])
un = np.nonzero(~seen)[0]
_, nn = kd.query(np.c_[pos[un], nrm[un] * 0.02], k=24, workers=4)
src = sub[nn]
oh[un] = oh[src].mean(1)
org[un] = np.median(org[src], 1)
acc[un] = np.median(acc[src], 1)
Lx[un] = np.median(Lx[src], 1)
print('texels', on.sum(), 'unseen %.3f' % (~seen).mean())
if JOIN:
    # On the legs every line has one owner, so it shows wherever its drawing can see it. Inside the thigh the front and the back diagonal meet in a V.
    leg = ~np.char.startswith(tl.astype(str), 'arm') & ~np.char.startswith(tl.astype(str), 'hand') & (pos[:, 1] < 1.07)
    org = np.where(leg, np.max([R[v]['line'] * (R[v]['see'] > 0) for v in DIRS], 0), org)
    j_ = JOIN
    for sg in (1, -1):
        inn = -sel[:, 0] * sg
        side_ = leg & (np.sign(pos[:, 0]) == sg) & (pos[:, 1] > 0.55)
        e = []
        for dz_ in (1, -1):
            q = side_ & (np.abs(inn - 0.72) < 0.05) & (sel[:, 2] * dz_ > 0) & (org > 0.5)
            e.append((np.median(pos[q, 2]), np.median(pos[q, 1])))
        (z1, y1), (z0, y0) = e
        m = side_ & (inn > 0.72) & (pos[:, 1] < 0.80)
        t = np.clip((pos[:, 2] - z0) / (z1 - z0), 0, 1)
        d_ = np.abs(pos[:, 1] - (y0 + (y1 - y0) * t - j_['dip'] * (1 - np.abs(2 * t - 1) ** 1.6)))
        org = np.where(m, np.clip(0.5 - (d_ - j_['width'] / 2) / 0.0024, 0, 1), org)
        Lx[m & (Lx > 14)] = 20.0
        print('thigh join', sg, np.round(e, 3).tolist())
mat = oh.argmax(1)
if TNAME:
    acc = np.insert(acc, TRACED, org, 1)
np.savez(
    f'work/body/{name}_texels.npz',
    on=on,
    pos=pos.astype(np.float32),
    nrm=nrm.astype(np.float32),
    L=Lx.astype(np.float32),
    mat=mat.astype(np.uint8),
    acc=acc.astype(np.float32),
    ishead=ishead,
    lab=tl,
    seen=seen,
)
