"""Jackets made from numbers, not from a sculpt. The cloth starts as the pilot's own body as a solid, spans its hollows, grows by a table of ease per height,
and is cut at hem, cuffs, neck and front. So it keeps the outline of whoever wears it, and it bends with the same weights.
jacket.py female_casual bomber out.glb [preview.png]        styles are in jackets/<style>.json, lengths in metres on the female body"""

import hashlib, sys, json, os, glob, numpy as np, cv2, igl, fast_simplification

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy import ndimage as nd
from scipy.spatial import ConvexHull, cKDTree
from skimage.measure import marching_cubes
from tools.rig import *
from tools.raster import raster
from tools import project, jacket_drawing

G = 0.005
LO = np.array([-0.52, 0.84, -0.30])
HI = np.array([0.52, 1.70, 0.26])
N = np.round((HI - LO) / G).astype(int) + 1
AX = [LO[i] + G * np.arange(N[i]) for i in range(3)]
S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def tab(rows, x, k=1):
    r = np.array(rows, float)
    o = np.argsort(r[:, 0])
    r = r[o]
    i = np.clip(np.searchsorted(r[:, 0], x) - 1, 0, len(r) - 2)
    t = np.clip((x - r[i, 0]) / (r[i + 1, 0] - r[i, 0]), 0, 1)
    t = t * t * (3 - 2 * t)
    return r[i, k] + (r[i + 1, k] - r[i, k]) * t


def smin(a, b, k):
    h = np.maximum(0, k - np.abs(a - b)) / k
    return np.minimum(a, b) - h * h * k * 0.25


class Wearer:
    """The body a jacket is cut on, in the rest pose the game dresses: distances to trunk and arms on a grid, and where along the arm each point is."""

    def __init__(s, id):
        s.id = id
        s.rig = r = PilotRig(s.id)
        d = np.load(f'work/body/{s.id}.npz')
        s.V0 = d['V']
        from tools.raster import Body

        b = Body(s.id)
        s.T = b.T
        s.UV = b.UV * [1, -1] + [0, 1]
        s.hd = d['ishead']
        s.names = r.names
        half = AX[0] >= -1e-9
        X = np.stack(np.meshgrid(AX[0][half], AX[1], AX[2], indexing='ij'), -1)
        s.half = half
        s.X = X
        h = hashlib.sha256()
        td = os.path.dirname(os.path.abspath(__file__))
        for fn in ('jacket.py', 'rig.py', 'shoulder.py', 'armpit.py', 'iron.py', 'raster.py'):
            h.update(open(os.path.join(td, fn), 'rb').read())
        h.update(open(f'work/body/{s.id}.npz', 'rb').read())
        h.update(json.dumps(r.cfg, sort_keys=True).encode())
        h.update(json.dumps(r.outfit, sort_keys=True).encode())
        for bn in r.names:
            h.update(np.asarray(r.j0[bn], np.float64).tobytes())
            h.update(np.asarray(r.G0[bn], np.float64).tobytes())
        MV = r.van.fk()
        for bn in r.names:
            h.update(np.asarray(MV[r.van.idx[bn]], np.float64).tobytes())
        cf = f'work/cache/wearer_{h.hexdigest()[:20]}.npz'
        if os.path.exists(cf):
            r.relax_hands()
            r.a_pose()
            c_ = np.load(cf)
            s.V, s.W, s.isarm, s.ft, s.fa, s.skin, s.fh, s.s = (c_[k] for k in ('V', 'W', 'isarm', 'ft', 'fa', 'skin', 'fh', 's'))
            s.j = r.j
            A, B, C = (s.j[k] for k in ('upperarm_l', 'lowerarm_l', 'hand_l'))
            s.arm = (A, B, C)
            s.L1 = np.linalg.norm(B - A)
            s.L = s.L1 + np.linalg.norm(C - B)
            return
        s.V, s.W = weights(s.id, r)
        s.j = r.j
        arm = np.array([k.startswith(('upperarm', 'lowerarm', 'hand')) or k.split('_')[0] in FIN for k in r.names])
        s.isarm = s.W[:, arm].sum(1) > 0.5
        hf = s.hd[s.T].all(1)
        af = s.isarm[s.T].sum(1) >= 2
        left = s.V[s.T][:, :, 0].mean(1) > 0
        q = X[::2, ::2, ::2]
        f = lambda F, V=s.V: nd.zoom(
            igl.signed_distance(q.reshape(-1, 3), V, F.astype(np.int64), sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0].reshape(
                q.shape[:3]
            ),
            [a / b for a, b in zip(X.shape[:3], q.shape[:3])],
            order=1,
            grid_mode=False,
        )
        neck = s.V[s.T][:, :, 1].mean(1) < 1.60
        s.ft = f(s.T[~af & ~hf | (hf & neck)])
        s.fa = f(s.T[af & ~hf & left])
        s.skin = f(s.T[~hf])
        s.hull()
        A, B, C = (s.j[k] for k in ('upperarm_l', 'lowerarm_l', 'hand_l'))
        s.arm = (A, B, C)
        s.L1 = np.linalg.norm(B - A)
        s.L = s.L1 + np.linalg.norm(C - B)
        s.s = s.along(X)
        os.makedirs('work/cache', exist_ok=True)
        tmp = f'{cf}.{os.getpid()}.npz'
        np.savez(tmp, V=s.V, W=s.W, isarm=s.isarm, ft=s.ft, fa=s.fa, skin=s.skin, fh=s.fh, s=s.s)
        os.replace(tmp, cf)

    def along(s, P):
        """Metres down the arm from the shoulder joint, 1.0 of s.L is the wrist."""
        A, B, C = s.arm
        P = P * np.where(np.arange(3) == 0, np.sign(P[..., :1]) + (P[..., :1] == 0), 1)
        u, v = unit(B - A), unit(C - B)
        a, b = (P - A) @ u, s.L1 + (P - B) @ v
        w = S(-0.03, 0.03, (P - B) @ unit(u + v))
        return a * (1 - w) + b * w

    def hull(s):
        """Cloth does not follow the skin into hollows: the outline of each level cut, stretched tight."""
        s.fh = s.ft.copy()
        x, z = s.X[:, 0, :, 0], s.X[:, 0, :, 2]
        for k in range(s.ft.shape[1]):
            i, j = np.nonzero(s.ft[:, k] < 0.004)
            if len(i) < 8:
                continue
            p = np.c_[x[i, j], z[i, j]]
            p = np.r_[p, p * [-1, 1]]
            h = ConvexHull(p)
            e = h.equations
            d = (e[:, 0][:, None, None] * x + e[:, 1][:, None, None] * z + e[:, 2][:, None, None]).max(0) + 0.004
            s.fh[:, k] = np.minimum(d, s.ft[:, k])


def sample(F, P):
    return nd.map_coordinates(F, ((P - LO) / G).T, order=1, mode='nearest')


def clip(V, T, val):
    """Cuts a mesh exactly along val=0 and keeps the positive side."""
    pos = val > 0
    n = pos[T].sum(1)
    out = [T[n == 3]]
    new = []
    at = {}
    V = list(V)

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in at:
            t = val[a] / (val[a] - val[b])
            at[k] = len(V)
            V.append(V[a] + (V[b] - V[a]) * t)
        return at[k]

    for t in T[(n == 1) | (n == 2)]:
        p = pos[t]
        k = int(np.nonzero(p == (p.sum() == 1))[0][0])
        a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        ab, ac = cut(a, b), cut(a, c)
        new += [(a, ab, ac)] if p.sum() == 1 else [(ab, b, c), (ab, c, ac)]
    T = np.concatenate(out + ([np.array(new)] if new else []))
    V = np.array(V)
    u, i = np.unique(T, return_inverse=True)
    return V[u], i.reshape(-1, 3)


def grow(w, c):
    """The cloth field on the full grid: below zero is inside the jacket's outer surface."""
    y = AX[1][None, :, None]
    x, z = w.X[..., 0], w.X[..., 2]
    k = c['span']
    F = w.ft * (1 - k) + w.fh * k
    th = np.arctan2(x, z + 0.02) / np.pi  # 0 front, .5 her side, 1 back
    t = c['taper']
    j0 = int((c.get('bust', 1.33) - LO[1]) / G)
    for j in range(j0, -1, -1):
        F[:, j] = np.minimum(F[:, j], F[:, j + 1] + t * G)
    e = (
        tab(c['ease'], y, 1) * (1 - S(0.15, 0.45, th))
        + tab(c['ease'], y, 2) * S(0.15, 0.45, th) * (1 - S(0.6, 0.9, th))
        + tab(c['ease'], y, 3) * S(0.6, 0.9, th)
    )
    q = c.get('quilt')
    if q:
        e = e + q['puff'] * (np.abs(np.sin(np.pi * (y - q['from']) / q['pitch'])) ** 0.55 - 0.5) * (y > q['from'])
    F = nd.gaussian_filter(F, c.get('smooth', 2.2))
    a = w.s / w.L
    if 'stand_off' in c:
        e = drawn_ease(w, c, F, th)
        es = drawn_sleeve(w, c, a)
    else:
        es = tab(c['sleeve'], a, 1)
    F = F - e
    if q:
        es = es + q['puff'] * 0.8 * (np.abs(np.sin(np.pi * w.s / q['pitch'])) ** 0.55 - 0.5) * (a > 0.0) * (a < q.get('sleeve_to', 0.9))
    A = nd.gaussian_filter(w.fa, 2.4) - es
    A = hang(w, c, A)
    F = smin(F, A, c.get('armhole', 0.035))
    F = smin(F, nd.gaussian_filter(w.skin, 0.9) - c.get('clear', 0.006), 0.02)
    F = over_the_arm(w, c, F)
    F = round_shoulder(w, c, F)
    F = nd.gaussian_filter(F, 0.8)
    return np.concatenate([F[:0:-1], F]), np.concatenate([w.ft[:0:-1], w.ft]), np.concatenate([w.fa[:0:-1], w.fa])


def hang(w, c, A):
    """A sleeve does not follow the dents of the arm under it: between deltoid, elbow and cuff the cloth runs in one line. "drape": the share of each dent that is filled, on the outside and on the inside of the arm."""
    ko, ki = c.get('drape', [0.85, 0.35])
    A_, B, C = w.arm
    d = unit(C - A_)
    out = unit(np.array([1, 0, 0]) - d * d[0])
    fw = np.cross(out, d)
    aa = np.linspace(-0.02, c['cuff'] - c.get('cuff_rib', 0.04) / w.L - 0.01, 70)
    ph = np.linspace(-np.pi, np.pi, 48, endpoint=False)
    rr = np.linspace(0.02, 0.13, 56)
    s_ = aa * w.L
    ax = np.where((s_ < w.L1)[:, None], A_ + s_[:, None] / w.L1 * (B - A_), B + (s_[:, None] - w.L1) / (w.L - w.L1) * (C - B))
    dr = np.cos(ph)[:, None] * out + np.sin(ph)[:, None] * fw
    P = ax[:, None, None] + rr[None, None, :, None] * dr[None, :, None]
    o = np.array([0, LO[1], LO[2]])
    v = nd.map_coordinates(A, ((P - o) / G).reshape(-1, 3).T, order=1, mode='nearest').reshape(P.shape[:3])
    i = np.argmax(v > 0, 2)
    none = ~(v > 0).any(2)
    i = np.where(none, len(rr) - 1, np.maximum(i, 1))
    v0, v1 = [np.take_along_axis(v, (i - k)[:, :, None], 2)[:, :, 0] for k in (1, 0)]
    r = rr[i - 1] + (rr[1] - rr[0]) * np.clip(-v0 / (v1 - v0 + 1e-9), 0, 1)
    D = np.zeros_like(r)
    for j in range(len(ph)):
        h = ConvexHull(np.r_[np.c_[aa, r[:, j]], [[aa[0], -1], [aa[-1], -1]]])
        e = h.equations
        e = e[e[:, 1] > 1e-6]
        D[:, j] = np.min(-(e[:, [0]] * aa + e[:, [2]]) / e[:, [1]], 0) - r[:, j]
    k = ki + (ko - ki) * S(-0.35, 0.5, np.cos(ph))
    D = nd.gaussian_filter(np.maximum(D, 0) * k, [2.5, 2.0], mode=['nearest', 'wrap'])
    D[-6:] *= np.linspace(1, 0, 6)[:, None]
    D[:5] *= np.linspace(0, 1, 5)[:, None]
    q = w.X - np.where((w.s < w.L1)[..., None], A_ + w.s[..., None] / w.L1 * (B - A_), B + (w.s[..., None] - w.L1) / (w.L - w.L1) * (C - B))
    f = (np.arctan2(q @ fw, q @ out) + np.pi) / (2 * np.pi) * len(ph)
    a = (w.s / w.L - aa[0]) / (aa[1] - aa[0])
    D = np.concatenate([D, D[:, :1]], 1)
    return A - nd.map_coordinates(D, [a, f], order=1, mode='constant', cval=0) * (a >= 0) * (a <= len(aa) - 1)


def over_the_arm(w, c, F):
    """Seen from the front, a large wheel rolls down the outside from shoulder to cuff: where it does not touch, the cloth bridges the dent."""
    R = c.get('wheel', 0.30)
    A, B, C = w.arm
    d = unit(C - A)
    out = unit(np.array([1, 0, 0]) - d * d[0])
    pad = int(R / G) + 4
    X = w.X
    k = (
        S(0.0, 0.35, ((X - A) @ out) / 0.10)
        * S(-0.13, -0.05, (X - A) @ d)
        * (1 - S(w.L * (c['cuff'] - 0.16), w.L * (c['cuff'] - 0.09), (X - A) @ d))
    )
    H = F.copy()
    for j in range(F.shape[2]):
        f = F[:, :, j]
        if f.min() > -0.004 or not (k[:, :, j] > 0).any():
            continue
        q = np.pad(f, pad, constant_values=1.0)
        near = np.where(q < 0, q, nd.distance_transform_edt(q > 0) * G - G / 2)
        grown = near < R
        back = nd.distance_transform_edt(grown) * G - G / 2
        H[:, :, j] = np.minimum(f, (R - back)[pad:-pad, pad:-pad])
    H = nd.gaussian_filter(H, 1.6)
    return F * (1 - k) + np.minimum(F, H) * k


def round_shoulder(w, c, F):
    """No corner on the tip of the shoulder: a ball of "ball" metres rolls inside the cloth there, and what it cannot fill is cut away."""
    A, B, C = w.arm
    R = c.get('ball', 0.85) * np.interp(w.L1, [0.23, 0.29], [0.045, 0.06])
    d = unit(C - A)
    out = unit(np.array([1, 0, 0]) - d * d[0])
    X = w.X - A - out * 0.03
    k = 1 - S(0.09, 0.16, np.linalg.norm(X * [1, 1, 0.8], axis=-1))
    deep = nd.distance_transform_edt(F < 0) * G - G / 2
    H = nd.distance_transform_edt(deep < R) * G - G / 2 - R
    H = nd.gaussian_filter(H, 1.5)
    return F * (1 - k) + np.maximum(F, H) * k


def drawn_ease(w, c, F, th):
    """How much the hanging cloth has to give or take at each height, so that its outline stands as far off her body as in the drawing."""
    q = c['stand_off']
    ys = AX[1]
    X0, Z0 = w.X[..., 0], w.X[..., 2]
    n = len(ys)
    E = np.zeros((3, n))
    lo = ys >= q[0, 0] - 0.03
    at = lambda k: np.interp(ys, q[:, 0], q[:, k]) * (1 - S(1.34, 1.46, ys)) + 0.009 * S(1.34, 1.46, ys)

    def ends(G, j):
        i = G[:, j] < 0
        return (X0[:, j][i].max(), Z0[:, j][i].max(), Z0[:, j][i].min()) if i.any() else None

    for j in range(n):
        b, g = ends(w.ft, j), ends(F, j)
        if b and g and ys[j] < 1.50:
            E[:, j] = b[1] + at(1)[j] - g[1], b[0] + at(2)[j] - g[0], g[2] - (b[2] - at(3)[j])
    ok = (ys > q[0, 0] - 0.04) & (ys < 1.42)
    E = np.stack([nd.gaussian_filter1d(np.where(ys > 1.40, 0.009, np.interp(ys, ys[ok], e[ok])), c.get('calm', 4)) for e in E])[
        :, None, :, None
    ]
    return E[0] * (1 - S(0.12, 0.42, th)) + E[1] * S(0.12, 0.42, th) * (1 - S(0.58, 0.88, th)) + E[2] * S(0.58, 0.88, th)


def drawn_sleeve(w, c, a):
    A, B, C = w.arm
    q = c['sleeve_off']
    d = unit(C - A)
    out = unit(np.array([1, 0, 0]) - d * d[0])
    s_ = w.s
    ax = np.where((s_ < w.L1)[..., None], A + s_[..., None] / w.L1 * (B - A), B + (s_[..., None] - w.L1) / (w.L - w.L1) * (C - B))
    r = w.X - ax
    k = (r @ out) / (np.linalg.norm(r, axis=-1) + 1e-6)
    o, u = np.interp(a, q[:, 0], q[:, 1]), np.interp(a, q[:, 0], q[:, 2])
    return (o + u) / 2 + (o - u) / 2 * k


def edges_of(T):
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, c = np.unique(e, axis=0, return_counts=True)
    d = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    k = {tuple(a) for a in u[c == 1]}
    return [tuple(a) for a in d if (min(a), max(a)) in k]


def loops(T):
    nx = {a: b for a, b in edges_of(T)}
    out = []
    while nx:
        a = next(iter(nx))
        l = [a]
        while l[-1] in nx:
            l.append(nx.pop(l[-1]))
        out.append(l)
    return out


def vnormals(V, T):
    f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n = np.zeros_like(V)
    np.add.at(n, T.ravel(), np.repeat(f, 3, 0))
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


class Shell:
    """The cut cloth: outer face, armhole seams, lining and rims. Charts: 0 trunk, 1 left sleeve, 2 right sleeve, 3 collar, 4 lining."""

    def __init__(s, w, c):
        s.w, s.c = w, c
        F, ft, fa = grow(w, c)
        s._grow = (F, ft, fa)
        s.F = F
        V, T, _, _ = marching_cubes(F, 0, spacing=(G,) * 3)
        V = V + LO
        T = (
            T[:, ::-1].astype(int)
            if np.einsum('ij,ij->i', np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), V[T].mean(1) - [0, 1.2, 0]).mean() < 0
            else T.astype(int)
        )
        s.gx = [nd.gaussian_filter(F, 1.0, order=[int(i == k) for k in range(3)]) / G for i in range(3)]
        V, T = s.cuts(V, T, ft, fa, rough=True)
        V, T = fast_simplification.simplify(V.astype(np.float32), T.astype(np.int32), target_count=c.get('triangles', 9000))
        V = V.astype(float)
        T = T.astype(int)
        for _ in range(3):
            V -= (
                s.normal(V)
                * sample(F, V)[:, None]
                / np.maximum(np.linalg.norm(np.stack([sample(g, V) for g in s.gx], 1), axis=1), 0.3)[:, None]
            )
        V, T = s.cuts(V, T, ft, fa)
        s.V, s.T = V, T

    def normal(s, P):
        g = np.stack([sample(k, P) for k in s.gx], 1)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)

    def cuts(s, V, T, ft, fa, rough=False):
        """rough leaves a margin, so that the fine cut later runs through clean triangles."""
        c, w = s.c, s.w
        m = 0.015 if rough else 0
        arm = lambda V: sample(fa, V) < sample(ft, V)
        V, T = clip(
            V,
            T,
            V[:, 1]
            - (
                np.interp(np.arctan2(np.abs(V[:, 0]), V[:, 2] + 0.02) / np.pi, c['hem_round'][:, 0], c['hem_round'][:, 1])
                if 'hem_round' in c
                else tab(c['hem'], np.abs(V[:, 0]), 1)
                if isinstance(c['hem'], list)
                else c['hem']
            )
            + m
            + np.where(arm(V) & (V[:, 1] < 1.25), 9, 0),
        )
        a = w.along(V) / w.L
        V, T = clip(V, T, np.where(arm(V) & (V[:, 1] < 1.25), (c['cuff'] - a) * w.L + m, 9))
        V, T = clip(V, T, s.line(V) - V[:, 1] + m)
        f = c.get('open')
        if f:
            V, T = clip(V, T, np.where(V[:, 2] > -0.03, np.abs(V[:, 0]) - tab(f, V[:, 1], 1) + m * 0.6, 9))
        import trimesh

        parts = trimesh.graph.connected_components(
            trimesh.Trimesh(V, T, process=False).face_adjacency, nodes=np.arange(len(T)), min_len=len(T) // 5
        )
        T = T[np.concatenate(parts)]
        u, i = np.unique(T, return_inverse=True)
        return V[u], i.reshape(-1, 3)


# --- the atlas: where each chart lies (x, y, width, height of 1024) ---
SIZE = 1024
TRUNK, SL, SR, COLLAR, LINING, RIM = (
    (0, 0, 1024, 470),
    (0, 480, 360, 440),
    (370, 480, 360, 440),
    (740, 480, 284, 300),
    (740, 790, 60, 60),
    (810, 790, 60, 60),
)
Y0, Y1 = 0.93, 1.62
A0 = -0.13


def place(box, u, v):
    return np.stack(
        [(box[0] + 1.5 + np.clip(u, 0, 1) * (box[2] - 3)) / SIZE, 1 - (box[1] + box[3] - 1.5 - np.clip(v, 0, 1) * (box[3] - 3)) / SIZE], -1
    )


class Jacket(Shell):
    def __init__(s, w, c, need_move=True):
        super().__init__(w, c)
        s.parts = []
        s.A1 = c['cuff'] * w.L + 0.012
        F, ft, fa = s._grow
        sm = lambda f: nd.gaussian_filter(f, 2.5)
        s.ft, s.fa = sm(ft), sm(fa)
        seam = s.seam(s.V)
        # height on the trunk by the length of its side line, so the shoulders get their share of the picture
        ys = np.linspace(Y0, Y1, 140)
        hw = np.array([(AX[0][(F[:, int((y - LO[1]) / G), :].min(1) < 0)].max(initial=0)) for y in ys])
        hw = np.minimum(hw, 0.21)
        s.arc = (ys, np.r_[0, np.cumsum(np.hypot(np.diff(ys), np.diff(nd.gaussian_filter1d(hw, 2))))])
        s.zc = (
            ys,
            np.array([(lambda q: (q.min() + q.max()) / 2 if len(q) else -0.03)(AX[2][(F[104, int((y - LO[1]) / G), :] < 0)]) for y in ys]),
        )
        s.zc = (ys, nd.gaussian_filter1d(np.where((ys > 1.0) & (ys < 1.5), s.zc[1], -0.03), 6))
        tv = lambda y: np.interp(y, ys, s.arc[1]) / s.arc[1][-1]
        for sg in (1, -1):
            V, T = clip(s.V, s.T, -seam)
            V, T = clip(V, T, V[:, 0] * sg)
            th = np.arctan2(V[:, 0] * sg, V[:, 2] - np.interp(V[:, 1], *s.zc)) / (2 * np.pi)
            th = np.where(th < -0.25, 0.5, np.maximum(th, 0))
            u = th if sg > 0 else 1 - th
            s.add('trunk', V, T, place(TRUNK, u, tv(V[:, 1])), s.normal(V))
            V, T = clip(s.V, s.T, seam)
            V, T = clip(V, T, V[:, 0] * sg)
            phi = s.around(V)
            V, T, phi = s.cut_tube(V, T, phi)
            a = w.along(V)
            s.add('sleeve_l' if sg > 0 else 'sleeve_r', V, T, place(SL if sg > 0 else SR, phi, (s.A1 - a) / (s.A1 - A0)), s.normal(V))
        s.lining()
        s.collar()
        s.V = np.concatenate([p['V'] for p in s.parts])
        n = np.cumsum([0] + [len(p['V']) for p in s.parts])
        s.T = np.concatenate([p['T'] + k for p, k in zip(s.parts, n)])
        s.UV = np.concatenate([p['UV'] for p in s.parts])
        s.N = np.concatenate([p['N'] for p in s.parts])
        s.at = np.concatenate([p['at'] for p in s.parts])
        s.part = np.concatenate([[p['name']] * len(p['T']) for p in s.parts])
        if c.get('drawing') and need_move:
            # where each point of the trunk is in the drawing's pose
            s.trunk = np.concatenate([[p['name'] == 'trunk'] * len(p['V']) for p in s.parts])
            f = w.T[~w.hd[w.T].all(1) & (w.isarm[w.T].sum(1) == 0)]
            _, i, q = igl.point_mesh_squared_distance(s.V, w.V, f.astype(np.int64))
            b = np.asarray(igl.barycentric_coordinates(np.ascontiguousarray(q), *[np.ascontiguousarray(w.V[f[i][:, k]]) for k in range(3)]))
            D = ((w.V0 - w.V)[f[i]] * b[:, :, None]).sum(1)
            u, j = np.unique(np.round(s.V, 5), axis=0, return_inverse=True)
            j = j.ravel()
            M = np.zeros((len(u), 3))
            np.add.at(M, j, D)
            M /= np.bincount(j)[:, None]
            q = cKDTree(u).query(u, k=20)[1]
            for _ in range(8):
                M = M[q].mean(1)
            s.move = M[j]

    def seam(s, V):
        """Above zero is sleeve. A set-in sleeve: a line over the shoulder, then the crease between arm and chest, where both are equally near."""
        at = np.array(s.c.get('seam', [[1.26, 0.178], [1.33, 0.170], [1.40, 0.170], [1.47, 0.172], [1.52, 0.166]]))
        k = S(*s.c.get('seam_crease', [1.35, 1.43]), V[:, 1])
        far = s.w.arm[0][0] - 0.193
        return k * (np.abs(V[:, 0]) - np.interp(V[:, 1], at[:, 0], at[:, 1]) - far) + (1 - k) * (sample(s.ft, V) - sample(s.fa, V))

    def hem(s):
        return s.c['hem'] if not isinstance(s.c['hem'], list) else s.c['hem'][0][1]

    def line(s, P):
        """Height of the neck's cut above each point."""
        n = s.c['neck']
        return (
            np.interp(P[:, 2], [n['back'][1], n['front'][1]], [n['back'][0], n['front'][0]])
            + (P[:, 2] - np.clip(P[:, 2], n['back'][1], n['front'][1])) * (n['front'][0] - n['back'][0]) / (n['front'][1] - n['back'][1])
            + np.maximum(0, np.abs(P[:, 0]) - n.get('wide', 0.085)) * 3
        )

    def add(s, name, V, T, UV, N, at=None):
        s.parts.append(dict(name=name, V=V, T=T, UV=UV, N=N, at=V if at is None else at))

    def around(s, V):
        """0 to 1 round the sleeve, the seam on the inner side."""
        A, B, C = s.w.arm
        Q = V * [1, 1, 1]
        Q = Q.copy()
        Q[:, 0] = np.abs(Q[:, 0])
        a = s.w.along(V)
        d = unit(C - A)
        out = unit(np.array([1, 0, 0]) - d * d[0])
        fw = np.cross(out, d)
        ax = np.where((a < s.w.L1)[:, None], A + np.outer(a / s.w.L1, B - A), B + np.outer((a - s.w.L1) / (s.w.L - s.w.L1), C - B))
        q = Q - ax
        return (np.arctan2(q @ fw, q @ out) / (2 * np.pi) + 0.5) % 1

    def cut_tube(s, V, T, phi):
        """Opens the sleeve along its inner seam: a triangle across the seam gets its own points on one side."""
        p = phi[T]
        x = np.ptp(p, axis=1) > 0.5
        V = list(V)
        phi = list(phi)
        T = T.copy()
        at = {}
        for i in np.nonzero(x)[0]:
            hi = (p[i] > 0.5).sum() >= 2
            for k in range(3):
                if (p[i, k] > 0.5) != hi:
                    q = (T[i, k], hi)
                    if q not in at:
                        at[q] = len(V)
                        V.append(V[T[i, k]])
                        phi.append(1.0 if hi else 0.0)
                    T[i, k] = at[q]
        return np.array(V), T, np.array(phi)

    def lining(s):
        c, t = s.c, s.c.get('thick', 0.006)
        V, T = s.V, s.T
        N = s.normal(V)
        e = edges_of(T)
        rim = np.unique(np.array(e))
        near = cKDTree(V[rim]).query(V)[0] < c.get('lining', 0.11)
        k = near[T].any(1)
        I = V - N * t
        u, i = np.unique(T[k], return_inverse=True)
        q = place(LINING, np.full(len(u), 0.5), np.full(len(u), 0.5))
        s.add('lining', I[u], i.reshape(-1, 3)[:, ::-1], q, -N[u], V[u])
        e = np.array(e)
        P = np.concatenate([V[e[:, 0]], V[e[:, 1]], I[e[:, 1]], I[e[:, 0]]])
        m = len(e)
        r = np.arange(m)
        T2 = np.concatenate([np.c_[r + m, r, r + 3 * m], np.c_[r + m, r + 3 * m, r + 2 * m]])
        n = np.cross(V[e[:, 1]] - V[e[:, 0]], N[e[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        s.add(
            'rim',
            P,
            T2[:, ::-1] if False else T2,
            place(RIM, np.full(4 * m, 0.5), np.full(4 * m, 0.5)),
            np.tile(n, (4, 1)),
            np.concatenate([V[e[:, 0]], V[e[:, 1]]] * 2),
        )

    def neckline(s, n=96):
        V = s.V
        e = np.unique(np.array(edges_of(s.T)))
        P = V[e]
        line = s.line(P)
        P = P[np.abs(line - P[:, 1]) < 0.004]
        P = P[P[:, 0] >= 0]
        ps = np.arctan2(P[:, 0], P[:, 2] + 0.045)
        o = np.argsort(ps)
        P = P[o]
        P[:, 1:] = np.stack([nd.gaussian_filter1d(P[:, k], 2, mode='nearest') for k in (1, 2)], 1)
        if not s.c.get('open'):
            P[0, 0] = 0.0
        P[-1, 0] = 0.0
        P = np.r_[P, (P[:-1] * [-1, 1, 1])[::-1]]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        g = s.c.get('gap', 0)
        r = min(s.c['collar'].get('round', 0.02), 0.05)
        e = r * (1 - np.cos(np.linspace(0, np.pi / 2, 9)[:-1]))
        t = np.r_[g + e, np.linspace(g + r, L[-1] - g - r, n - 16), (L[-1] - g - e)[::-1]]
        Q = np.stack([np.interp(t, L, nd.gaussian_filter1d(P[:, k], 3, mode='nearest')) for k in range(3)], 1)
        if not s.c.get('open') and not g:
            Q[[0, -1], 0] = 0.0
        return Q, t

    def collar(s):
        """A closed profile swept round the neckline. Each profile point is [out, up]; "front" and "back" give the two ends of the sweep, mixed by how far round it is."""
        c = s.c.get('collar')
        if not c:
            return
        Q, t = s.neckline()
        n = len(Q)
        d = np.gradient(Q, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        if not s.c.get('gap') and not s.c.get('open'):
            d[0] = d[-1] = [np.sign(d[1][0]), 0, 0]
        out = np.cross(d, [0, 1, 0])
        out /= np.linalg.norm(out, axis=1, keepdims=True)
        out *= np.sign((out * (Q - [0, 0, -0.045])).sum(1, keepdims=True))
        u = (t - t[0]) / (t[-1] - t[0])
        back = S(*c.get('mix', [0.0, 0.40]), np.minimum(u, 1 - u))
        A, B = [
            q - np.array([0, c.get('sink', 0)]) * (q[:, 1:] < 0)
            for q in (np.array(c['front'], float), np.array(c.get('back', c['front']), float))
        ]
        pr = A[None] * (1 - back)[:, None, None] + B[None] * back[:, None, None]
        m = pr.shape[1]
        k = c.get('fine', 3)
        f = lambda a: np.stack(
            [
                nd.gaussian_filter1d(np.interp(np.arange(m * k) / k, np.arange(m + 1), np.r_[a[:, j], a[0, j]]), k * 0.45, mode='wrap')
                for j in (0, 1)
            ],
            1,
        )
        pr = np.stack([f(a) for a in pr])
        m *= k
        if c.get('open_ends', bool(s.c.get('open') or s.c.get('gap'))):  # the ends close in a half circle, not like a cut tube
            r = c.get('round', 0.02)
            e = np.clip(np.minimum(t - t[0], t[-1] - t) / r, 0, 1)
            g = np.sqrt(np.maximum(1 - (1 - e) ** 2, 0.0))[:, None, None]
            mid = pr.mean(1, keepdims=True)
            pr = mid + (pr - mid) * np.maximum(g, 0.08)
        else:
            g = np.ones((n, 1, 1))
        P = Q[:, None] + out[:, None] * pr[:, :, :1] + np.array([0, 1, 0]) * pr[:, :, 1:]
        if c.get('lies'):
            R = P.reshape(-1, 3)
            for _ in range(6):
                h = c['lies'] - sample(s.F, R)
                R += s.normal(R) * np.maximum(h, 0)[:, None] * (np.repeat(np.arange(m)[None], n, 0).ravel() >= 0)[:, None] * 0.7
            P = R.reshape(n, m, 3)
        if c.get('fluff'):
            r = np.random.default_rng(3)
            q = nd.gaussian_filter(r.normal(size=(n, m)), (1.0, 0.8), mode=('nearest', 'wrap'))
            P += (
                ((P - P.mean(1, keepdims=True)) / (np.linalg.norm(P - P.mean(1, keepdims=True), axis=2, keepdims=True) + 1e-9))
                * (q / q.std())[:, :, None]
                * c['fluff']
                * g
            )
        idx = np.arange(n * (m + 1)).reshape(n, m + 1)
        P = np.concatenate([P, P[:, :1]], 1)
        a, b, e, g = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
        T = np.concatenate([np.stack([a, b, e], -1).reshape(-1, 3), np.stack([a, e, g], -1).reshape(-1, 3)])
        V = P.reshape(-1, 3)
        uu, vv = np.repeat(u, m + 1), np.tile(np.arange(m + 1) / m, n)
        at = np.repeat(Q, m + 1, 0)
        cen = P[:, :-1].mean(1)
        nn = vnormals(V, T)
        if (nn * (V - np.repeat(cen, m + 1, 0))).sum() < 0:
            T = T[:, ::-1]
            nn = -nn
        nr = nn.reshape(n, m + 1, 3)
        if c.get('open_ends', bool(s.c.get('open') or s.c.get('gap'))):
            for i0, j0, st in ((0, 8, 1), (n - 1, n - 9, -1)):  # the closed ends look outwards from the middle of the roll
                for i in range(i0, j0, st):
                    k = 1 - abs(i - i0) / 8
                    q = unit2(P[i] - cen[j0])
                    nr[i] = unit2(nr[i] * (1 - k) + q * k)
        nr[:, 0] = nr[:, -1] = unit2(nr[:, 0] + nr[:, -1])
        s.add('collar', V, T, place(COLLAR, uu, vv), nr.reshape(-1, 3), at)
        for i in (0, n - 1):
            r = P[i, :-1]
            W = np.r_[r, [r.mean(0)]]
            T = np.c_[np.arange(m), (np.arange(m) + 1) % m, np.full(m, m)]
            q = vnormals(W, T)[-1]
            o = d[i] * (1 if i else -1)
            T = T if q @ o > 0 else T[:, ::-1]
            s.add(
                'collar',
                W,
                T,
                place(COLLAR, np.full(m + 1, u[i]), np.r_[np.arange(m) / m, 0.5]),
                np.r_[nr[i, :-1], [o]],
                np.tile(Q[i], (m + 1, 1)),
            )

    def weights(s):
        d2, f, c = igl.point_mesh_squared_distance(s.at, s.w.V, s.w.T[~s.w.hd[s.w.T].all(1)].astype(np.int64))
        F = s.w.T[~s.w.hd[s.w.T].all(1)][f]
        b = np.asarray(igl.barycentric_coordinates(c, *[np.ascontiguousarray(s.w.V[F[:, k]]) for k in range(3)]))
        W = (s.w.W[F] * b[:, :, None]).sum(1)
        u, i = np.unique(np.round(s.at, 5), axis=0, return_inverse=True)
        i = i.ravel()
        M = np.zeros((len(u), W.shape[1]))
        np.add.at(M, i, W)
        M /= M.sum(1, keepdims=True)
        t = cKDTree(u)
        q = t.query(u, k=14, distance_upper_bound=0.045)
        g = np.where(np.isfinite(q[0]), np.exp(-((np.where(np.isfinite(q[0]), q[0], 0) / 0.018) ** 2)), 0)
        j = np.where(q[1] < len(u), q[1], 0)
        for _ in range(s.c.get('soft', 2)):
            M = (M[j] * g[:, :, None]).sum(1) / g.sum(1, keepdims=True)
        return M[i]


def unit2(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


# ---------- paint ----------
def stamps(name, col):
    """Small drawn patches, 256 x 256 RGBA. col is a list of colours."""
    I = np.zeros((1024, 1024, 4), np.uint8)
    c = [tuple(int(v) for v in k) + (255,) for k in col]
    pl = lambda p, k: cv2.fillPoly(I, [np.int32(np.array(p) * 1024)], c[k])
    if name == 'chequer':
        for i in range(5):
            for j in range(3):
                cv2.rectangle(
                    I, (int(i * 204.8), int((j + 1) * 204.8)), (int((i + 1) * 204.8) - 1, int((j + 2) * 204.8) - 1), c[(i + j) % 2], -1
                )
    elif name == 'wings':
        for m in (0, 1):
            f = lambda p: [(1 - x, y) if m else (x, y) for x, y in p]
            for k, (y, w) in enumerate(((0.38, 0.0), (0.47, 0.09), (0.56, 0.18), (0.64, 0.27))):
                pl(f([(0.50, y - 0.02), (w, y - 0.05), (w + 0.05, y + 0.045), (0.50, y + 0.075)]), k % len(c))
        cv2.ellipse(I, (512, 520), (95, 135), 0, 0, 360, c[0], -1)
        cv2.ellipse(I, (512, 520), (58, 92), 0, 0, 360, c[-1], -1)
    elif name == 'letter_v':
        o = [
            (0.06, 0.10),
            (0.40, 0.10),
            (0.40, 0.20),
            (0.345, 0.20),
            (0.50, 0.62),
            (0.655, 0.20),
            (0.60, 0.20),
            (0.60, 0.10),
            (0.94, 0.10),
            (0.94, 0.20),
            (0.86, 0.20),
            (0.59, 0.92),
            (0.41, 0.92),
            (0.14, 0.20),
            (0.06, 0.20),
        ]
        pl(o, 0)
        cv2.polylines(I, [np.int32(np.array(o) * 1024)], True, c[1], 26, cv2.LINE_AA)
    elif name == 'bars':
        for k in range(len(c)):
            pl([(0.1 + 0.27 * k, 0.15), (0.37 + 0.27 * k, 0.15), (0.27 + 0.27 * k, 0.85), (0.0 + 0.27 * k, 0.85)], k)
    elif name == 'chevrons':
        for k in (0, 1):
            y = 0.18 + 0.32 * k
            pl([(0.0, y), (0.5, y + 0.32), (1, y), (1, y + 0.17), (0.5, y + 0.49), (0, y + 0.17)], 0)
    I = I.astype(np.float32)
    a = I[:, :, 3:] / 255
    I[:, :, :3] *= a
    I = cv2.resize(I, (256, 256), interpolation=cv2.INTER_AREA)
    a = I[:, :, 3:] / 255
    I[:, :, :3] /= np.maximum(a, 1e-3)
    return I


def folds(s, seed=5):
    """The relief of the cloth on the atlas, in metres: gathers over hem and cuffs, folds in the elbow, pulls from the armpit."""
    c = s.c.get('folds', {})
    r = np.random.default_rng(seed)
    H = np.zeros((SIZE, SIZE))
    yy, xx = np.mgrid[:SIZE, :SIZE]
    w = s.w

    def stroke(box, p, q, wd, dp):
        """p and q: (0..1 across, 0..1 up) in a chart; wd in pixels."""
        P, Q = [np.array([box[0] + k[0] * box[2], box[1] + (1 - k[1]) * box[3]]) for k in (p, q)]
        x0, y0 = np.maximum(np.minimum(P, Q) - 4 * wd, [box[0], box[1]]).astype(int)
        x1, y1 = np.minimum(np.maximum(P, Q) + 4 * wd, [box[0] + box[2], box[1] + box[3]]).astype(int)
        if x1 <= x0 or y1 <= y0:
            return
        X = np.stack([xx[y0:y1, x0:x1], yy[y0:y1, x0:x1]], -1) - P
        d = Q - P
        L = np.linalg.norm(d) + 1e-6
        d /= L
        t = (X @ d) / L
        bow = np.sin(np.clip(t, 0, 1) * np.pi) * L * 0.08 * np.sign(dp)
        n = X @ np.array([-d[1], d[0]]) - bow
        f = np.sin(np.clip(t, 0, 1) * np.pi) ** 0.7
        ww = wd * (0.45 + 0.55 * f)
        H[y0:y1, x0:x1] += abs(dp) * f * np.exp(-((n / ww) ** 2)) - abs(dp) * 0.6 * f * np.exp(-(((n - 1.7 * ww) / ww) ** 2))

    ys, arc = s.arc
    tv = lambda y: float(np.interp(y, ys, arc) / arc[-1])
    av = lambda a: (s.A1 - a) / (s.A1 - A0)
    hem = s.hem() + s.c.get('hem_rib', 0)
    cuff = s.c['cuff'] * w.L - s.c.get('cuff_rib', 0)
    J = lambda a, b: r.uniform(a, b)
    D = c.get('depth', 0.004)
    for k in range(c.get('hem', 0)):
        u = (k + J(0.1, 0.9)) / c['hem']
        stroke(
            TRUNK,
            (u, tv(hem - 0.004)),
            (u + J(-0.012, 0.012), tv(hem + J(0.025, 0.085))),
            J(5, 9),
            D * J(0.6, 1.1) * (1 if J(0, 1) > 0.5 else -1),
        )
    for m, b in ((1, SL), (-1, SR)):
        for k in range(c.get('cuff', 0)):
            u = (k + J(0.1, 0.9)) / c['cuff']
            stroke(
                b,
                (u, av(cuff + 0.004)),
                (u + J(-0.04, 0.04), av(cuff - J(0.025, 0.08))),
                J(5, 9),
                D * J(0.6, 1.1) * (1 if J(0, 1) > 0.5 else -1),
            )
        for k in range(c.get('elbow', 0)):
            a = w.L1 + (k / (max(c['elbow'], 2) - 1) - 0.5) * 0.13
            u = J(0.10, 0.22) if k % 2 else J(0.62, 0.74)
            stroke(
                b,
                (u - 0.08, av(a + J(-0.015, 0.015))),
                (u + J(0.12, 0.24), av(a + J(-0.035, 0.035))),
                J(7, 12),
                D * J(0.8, 1.3) * (1 if k % 3 else -1),
            )
        for k in range(c.get('armpit', 0)):
            f = 0.23 if m > 0 else 0.77
            g = -1 if m > 0 else 1
            q = (-1) ** k
            stroke(
                TRUNK,
                (f + q * g * 0.02, tv(1.30 + J(-0.02, 0.03))),
                (f + q * g * J(0.07, 0.13), tv(1.30 + J(-0.12, 0.07))),
                J(7, 12),
                D * J(0.8, 1.2),
            )
        for k in range(c.get('waist', 0)):
            f = 0.25 if m > 0 else 0.75
            y = 1.10 + 0.14 * k / max(c['waist'] - 1, 1)
            stroke(
                TRUNK,
                (f - J(0.03, 0.09), tv(y + J(-0.02, 0.02))),
                (f + J(0.03, 0.09), tv(y + J(-0.02, 0.02))),
                J(7, 11),
                D * J(0.7, 1.1) * (1 if k % 2 else -1),
            )
    return H


def fur(seed=8):
    """Tufts: a soft random relief, about -1 to 1, on the whole atlas."""
    r = np.random.default_rng(seed)
    f = lambda k: (lambda g: g / g.std())(nd.gaussian_filter(r.normal(size=(SIZE, SIZE)), k, mode='wrap'))
    return np.clip(f(5.0) * 0.7 + f(2.2) * 0.35, -1.6, 1.6) / 1.6


def paint(s, need_albedo=True):
    """Albedo, roughness and metal, and a normal picture, from the style's list of layers. Every condition is a sum over named distances in metres."""
    c, w = s.c, s.w
    uv = s.UV[s.T]
    I, B, _ = raster(np.stack([uv[:, :, 0] * SIZE, (1 - uv[:, :, 1]) * SIZE], -1), (SIZE, SIZE))
    on = I >= 0
    ti = I[on]
    b = B[on][:, :, None]
    P = (s.V[s.T[ti]] * b).sum(1)
    at = (s.at[s.T[ti]] * b).sum(1)
    part = s.part[ti]
    q = (uv[ti] * b).sum(1)
    x, y, z = P.T
    ax = np.abs(x)
    a = w.along(P)
    hem = y - s.hem()
    neck = s.line(P) - y
    op = tab(c['open'], y, 1) if c.get('open') else 0 * y
    ys, arc = s.arc
    lx = lambda box: (q[:, 0] * SIZE - box[0]) / box[2]
    ly = lambda box: 1 - ((1 - q[:, 1]) * SIZE - box[1]) / box[3]
    th = np.where(lx(TRUNK) > 0.5, 1 - lx(TRUNK), lx(TRUNK)) * 2
    phi = np.where(part == 'sleeve_l', lx(SL), lx(SR))
    cu, cv = lx(COLLAR), ly(COLLAR)
    env = dict(
        x=x,
        y=y,
        z=z,
        ax=ax,
        side=np.sign(x),
        th=th,
        s=a,
        a=a / w.L,
        phi=phi,
        hem=hem,
        cuff=c['cuff'] * w.L - a,
        edge=ax - op,
        neck=neck,
        cu=cu,
        cv=cv,
        trunk=part == 'trunk',
        sleeve=np.char.startswith(part, 'sleeve'),
        left=part == 'sleeve_l',
        right=part == 'sleeve_r',
        collar=part == 'collar',
        lining=part == 'lining',
        rim=part == 'rim',
        front=(th < 0.5) & (part == 'trunk'),
        back=(th >= 0.5) & (part == 'trunk'),
        seam=np.abs(s.seam(P)),
        fur=fur()[on],
        sin=np.sin,
        cos=np.cos,
        abs=np.abs,
        pi=np.pi,
        minimum=np.minimum,
        maximum=np.maximum,
        where=np.where,
        S=S,
        mod=np.mod,
    )
    ev = lambda e: np.broadcast_to(np.asarray(eval(e, {'__builtins__': {}}, env)), x.shape)
    H = folds(s, c.get('seed', 5))
    n = len(x)
    mats = c['materials']
    names = list(mats)
    M = np.full(n, names.index(c['cloth']))
    mul = np.ones(n)
    dv = np.zeros(n)
    keep = np.ones(n)
    over = np.zeros((n, 4), np.float32)
    Hx = np.zeros((SIZE, SIZE))
    hx = np.zeros(n)
    for l in c['layers']:
        m = ev(l['if']).astype(bool) if 'if' in l else np.ones(n, bool)
        if 'mat' in l:
            M[m] = names.index(l['mat'])
        if 'flat' in l:
            keep[m] = 1 - l['flat']
        if 'ridge' in l:
            hx += m * ev(l['ridge'])
        if need_albedo:
            if 'line' in l:
                d = np.abs(ev(l['line']))
                mul *= 1 - m * (1 - l.get('dark', 0.55)) * (1 - S(l.get('width', 0.0012) * 0.6, l.get('width', 0.0012) * 1.6, d))
            if 'light' in l:
                dv += m * ev(l['light'])
            if 'stamp' in l:
                im = stamps(l['stamp'], l['colors'])
                u = (ev(l['u']) / l['size'][0] + 0.5) * 256
                v = (0.5 - ev(l['v']) / l['size'][1]) * 256
                g = m & (u > 0) & (u < 255) & (v > 0) & (v < 255)
                t = cv2.remap(im, u[g].astype(np.float32)[:, None], v[g].astype(np.float32)[:, None], cv2.INTER_LINEAR)[:, 0]
                o = over[g]
                al = t[:, 3:] / 255
                over[g] = np.c_[o[:, :3] * (1 - al) + t[:, :3] * al, np.maximum(o[:, 3:], t[:, 3:])]
    K = np.ones((SIZE, SIZE))
    K[on] = keep
    H *= cv2.GaussianBlur(K.astype(np.float32), (0, 0), 2)
    Hx[on] = hx
    H += Hx
    px = 0.0011
    gu, gv = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / (2 * px), (np.roll(H, 1, 0) - np.roll(H, -1, 0)) / (2 * px)
    if need_albedo:
        g = 0.62 - (gv[on] * 0.75 + gu[on] * 0.25) * c.get('fold_light', 0.9)
        fa, ft = sample(s.fa, P), sample(s.ft, P)
        g -= env['trunk'] * 0.22 * (1 - S(0.015, 0.07, fa))
        g -= env['sleeve'] * 0.18 * (1 - S(0.02, 0.07, ft))
        g -= (env['trunk'] | env['sleeve']) * 0.20 * (1 - S(0.0, 0.022, neck))
        g += dv
        A = np.array([[mats[k][q] for q in ('shade', 'base', 'light')] for k in names], float)
        sh, ba, li = A[M, 0], A[M, 1], A[M, 2]
        t = S(0.36, 0.52, g)[:, None]
        h = S(0.74, 0.90, g)[:, None]
        C = (sh + (ba - sh) * t) * (1 - h) + li * h
        al = over[:, 3:] / 255
        C = C * (1 - al) + over[:, :3] * (0.80 + 0.20 * t) * al
        C = np.clip(C * mul[:, None], 0, 255)
        if c.get('drawing'):
            d = env['trunk'] | env['sleeve']
            mv = (s.move[s.T[ti]] * b).sum(1)
            near = P[env['sleeve'] & (env['seam'] < 0.0025)]
            ds = cKDTree(near).query(P)[0]
            got = c['drawing'].paint(s, P + mv, part, th, a, phi, c, ds)
            C[d] = (got * (1 - 0.45 * (1 - S(0.0007, 0.0022, env['seam'])))[:, None])[d]
            for l in c.get('over_drawing', []):
                m = ev(l['if']).astype(bool) & d
                k = np.clip((l['width'] / 2 - np.abs(ev(l['stripe']))) / 0.0012 + 0.5, 0, 1) * m
                C = C * (1 - k[:, None]) + np.array(l['color'], float) * (1 - 0.18 * (1 - t)) * k[:, None]
            H[on] = np.where(d, 0, H[on])
            if 'collar_drawn' in c:
                d = env['collar']
                C[d] = c['drawing'].paint_collar(cu[d], cv[d], c)
    elif c.get('drawing'):
        H[on] = np.where(env['trunk'] | env['sleeve'], 0, H[on])
    mr = np.zeros((SIZE, SIZE, 3))
    mr[on] = np.c_[
        np.full(n, 128),
        np.array([mats[k].get('rough', 0.85) for k in names])[M] * 255,
        np.array([mats[k].get('metal', 0) for k in names])[M] * 255,
    ]
    nn = np.stack([-gu * 0.8, -gv * 0.8, np.ones_like(H)], -1)
    nn /= np.linalg.norm(nn, axis=2, keepdims=True)
    nn[~on] = [0, 0, 1]
    # bleed the borders outwards
    i = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
    mr = mr[i[0], i[1]]
    if need_albedo:
        alb = np.zeros((SIZE, SIZE, 3))
        alb[on] = C
        alb = alb[i[0], i[1]].astype(np.uint8)
    else:
        alb = None
    return alb, mr.astype(np.uint8), ((nn * 0.5 + 0.5) * 255).round().astype(np.uint8)


def export(s, out, pics):
    from tools.export_glb import Bin, top4, weld
    from tools import joints
    from pygltflib import Scene, Node, Skin, Buffer, Sampler

    alb, mr, nor = pics
    w = s.w
    r = w.rig
    B = Bin()
    g = B.g
    g.samplers = [Sampler(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)]
    W = s.weights()
    W2, names, on, shear = joints.helpers(r, s.V, W)
    J, Wt = top4(W2)
    V = s.V - [0, r.cfg['keep_figure']['lower'], 0]
    mat = B.material('jacket', alb[:, :, ::-1], mr[:, :, ::-1], nor[:, :, ::-1], jpg=93 if len(alb) > SIZE else 0)
    m = B.mesh('jacket', V, unit2(s.N), s.UV * [1, -1] + [0, 1], J, Wt, s.T, mat)
    idx = {k: 2 + i for i, k in enumerate(names)}
    kids = {k: [idx[c] for c in r.names if r.parent[c] == k] + [idx[h] for h, b in on.items() if b == k] for k in r.names}
    g.nodes = (
        [Node(name='Armature', children=[1, idx['root']]), Node(name='jacket', mesh=m, skin=0)]
        + [
            Node(name=k, translation=[float(x) for x in r.T[k]], rotation=[float(x) for x in r.Q[k]], children=kids[k] or None)
            for k in r.names
        ]
        + [Node(name=k, translation=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0, 1.0]) for k in on]
    )
    rest = r.world()
    ibm = low_binds(rest, names, r.cfg['keep_figure']['lower'], on, shear)
    g.skins = [Skin(name='Armature', joints=[idx[k] for k in names], inverseBindMatrices=B.acc(ibm.reshape(-1, 16), 'MAT4'))]
    g.buffers = [Buffer(byteLength=len(B.b))]
    g.set_binary_blob(bytes(B.b))
    g.save_binary(out)
    return W


def look_up(style, body):
    """A style file; "like" names the style whose values fill in what it leaves out, "on" holds what differs on one body."""
    c = json.load(open(f'{project.ROOT}/jackets/{style}.json'))
    like = c.pop('like', None)
    c = {**c, **c.pop('on', {}).get(body, {})}
    return {**look_up(like, body), **c} if like else c


def build(id, style, need_albedo=True):
    """The cut jacket and its pictures: from the style's layers and the drawing, as they are before the surface is drawn again."""
    b = project.split(id)[0]
    c = look_up(style, b)
    w = Wearer(id)
    if os.path.exists(f'{project.ROOT}/pilots/{b}/refs/jacket_{style}/left_side.png'):
        c['drawing'] = jacket_drawing.Drawing(f'{b}_casual', style, c)
        c = c['drawing'].fit(c, w)
    s = Jacket(w, c, need_move=need_albedo)
    return s, paint(s, need_albedo=need_albedo)


def main(id, style, out, look=None):
    b = project.split(id)[0]
    f = f'{project.ROOT}/work/look/jacket_{b}_{style}.png'
    has_drawn = os.path.exists(f) and bool(glob.glob(f'{project.ROOT}/pilots/{b}/drawn/jacket_{style}/*.jpg'))
    s, pics = build(id, style, need_albedo=not has_drawn)
    if has_drawn:
        pics = (cv2.imread(f)[:, :, ::-1], *pics[1:])  # the surface drawn again (tools/redraw.py)
    export(s, out, pics)
    print(style, 'on', id, 'triangles', len(s.T))
    if look:
        cv2.imwrite(look, pics[0][:, :, ::-1])
    return s, pics


if __name__ == '__main__':
    main(*sys.argv[1:5])
