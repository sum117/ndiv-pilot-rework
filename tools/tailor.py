"""Cuts a modelled front off an outfit and closes it with one smooth surface, for clothes of another cut on the same body: a tunic with a standing collar out of a coat with lapels.
Runs inside build_body.py, with "cut" in body.json. Metres, both sides alike."""

import numpy as np

unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def flat_ears(V, k):
    """Lays the ears against the head, for a headset or hair that covers them: of what stands out from the side of the head the part k stays."""
    y, z = V[:, 1], V[:, 2]
    side = np.interp(y, [1.60, 1.63, 1.65, 1.67, 1.69, 1.71], [0.060, 0.062, 0.074, 0.080, 0.087, 0.094])
    near = np.clip((-0.015 - z) / 0.012, 0, 1) * (y > 1.61) * (y < 1.715)
    out = np.maximum(np.abs(V[:, 0]) - side, 0) * (1 - k) * near
    return V - np.c_[np.sign(V[:, 0]) * out, 0 * y, 0 * y]


def pull(V, pulls):
    """A head of its own: each pull moves what lies within `size` (metres, x y z) of `at` by `move`, fully in the middle and softly less outwards. x counts from the middle, so both sides move alike, or with "only" 1 her left and -1 her right."""
    V = V.copy()
    for q in pulls:
        side = np.where(V[:, 0] < 0, -1.0, 1.0)
        P = np.c_[np.abs(V[:, 0]), V[:, 1:]]
        d = np.linalg.norm((P - q['at']) / q['size'], axis=1)
        w = np.clip(1 - d, 0, 1)
        w = w * w * (3 - 2 * w) * (side == q.get('only', side))
        x, y, z = q['move']
        V += w[:, None] * np.c_[side * x * np.clip(P[:, 0] / 0.02, 0, 1), np.full(len(V), y), np.full(len(V), z)]
    return V


def pieces(n, F):
    p = list(range(n))

    def find(a):
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    for f in F:
        for a in f[1:]:
            p[find(a)] = find(f[0])
    return np.array([find(i) for i in range(n)])


def drop(V, F, boxes):
    """Leaves out the loose pieces that lie inside a box [[x from, y from, z from], [x to, y to, z to]], x from the middle outwards: buttons, pins, a ribbon bar."""
    c = pieces(len(V), F)
    A = V * [1, 1, 1]
    gone = set()
    for k in np.unique(c):
        P = A[c == k]
        P = P * [np.sign(P[:, 0].mean()) or 1, 1, 1]
        if any((P.min(0) >= lo).all() and (P.max(0) <= hi).all() for lo, hi in np.array(boxes, float)):
            gone.add(k)
    print('tailor: pieces left out', len(gone))
    return [f for f in F if c[f[0]] not in gone]


def ring(q, n=48):
    """The neckline: an ellipse around the neck, higher at the back. {"x": half width, "front": [y, z], "back": [y, z]}"""
    a = np.arange(n) / n * 2 * np.pi
    (y0, z0), (y1, z1) = q['front'], q['back']
    k = (1 + np.cos(a)) / 2
    return np.stack([q['x'] * np.sin(a), y1 + (y0 - y1) * k, z1 + (z0 - z1) * k], 1)


def close(V, F, free, q):
    """free: the faces that may go. q: {"width": [[y, half width], ...], "neck": {"above", "x", "z": [middle, half]}, "edge": neckline, "from": [x, y, z] that sees all of it, "towards": direction, "grid": metres}"""
    from mathutils.geometry import delaunay_2d_cdt

    C = np.array([V[f].mean(0) for f in F])
    w = np.array(q['width'])
    e = q['neck']
    go = (C[:, 2] > q.get('behind', 0)) & (np.abs(C[:, 0]) < np.interp(C[:, 1], w[:, 0], w[:, 1], 0, 0))
    go |= (C[:, 1] > e['above']) & (np.hypot(C[:, 0] / e['x'], (C[:, 2] - e['z'][0]) / e['z'][1]) < 1)
    go &= free
    E = {}
    for i, f in enumerate(F):
        for a, b in zip(f, f[1:] + f[:1]):
            E[(a, b)] = i
    # the loop around the hole, in the order of the faces that go
    nxt = {}
    for (a, b), i in E.items():
        if go[i] and (b, a) in E and not go[E[(b, a)]]:
            nxt[a] = b
    loops = []
    while nxt:
        l = [next(iter(nxt))]
        while l[-1] in nxt:
            l.append(nxt.pop(l[-1]))
        loops.append(l[:-1] if l[-1] == l[0] else l)
    loops.sort(key=len)
    rim = loops[-1]
    print('tailor: faces cut', int(go.sum()), 'rims', [len(l) for l in loops])
    kept = [f for f, g in zip(F, go) if not g]
    o, d = np.array(q['from'], float), unit(np.array(q['towards'], float))
    r = unit(np.cross([0, 1, 0], d))
    u = np.cross(d, r)

    def chart(P):
        D = unit(P - o)
        k = 1 / (1 + D @ d)
        return np.stack([D @ r * k, D @ u * k], -1)

    def back(p):
        s = (p**2).sum(-1, keepdims=True)
        return (2 * p[..., :1] * r + 2 * p[..., 1:] * u + (1 - s) * d) / (1 + s)

    R = ring(q['edge'])
    a, b = chart(V[rim]), chart(R)
    # how far the surface lies from the eye, smooth, led by the rim, the cloth around it and the neckline
    near = {v for f in kept for v in f} - set(rim)
    lead = np.array(sorted(near))
    L = V[lead]
    m = (np.linalg.norm(L[:, None] - V[rim][None], axis=2).min(1) < q.get('lead', 0.035)) & (L @ d > o @ d - 0.05)
    K = np.r_[V[rim], L[m], R] if 'through' not in q else np.r_[V[rim], L[m], R, np.array(q['through'], float)]
    soft = np.r_[np.zeros(len(rim)), np.full(m.sum(), 1e-3), np.zeros(len(K) - len(rim) - m.sum())]
    kp = chart(K)
    dist = np.linalg.norm(K - o, axis=1)
    U = lambda s: np.where(s > 0, s * np.log(np.maximum(s, 1e-12)), 0)
    M = U(((kp[:, None] - kp[None]) ** 2).sum(2)) + np.diag(soft)
    Q = np.c_[np.ones(len(kp)), kp]
    S = np.linalg.lstsq(np.r_[np.c_[M, Q], np.c_[Q.T, np.zeros((3, 3))]], np.r_[dist, np.zeros(3)], rcond=None)[0]
    far = lambda p: U(((p[:, None] - kp[None]) ** 2).sum(2)) @ S[: len(kp)] + np.c_[np.ones(len(p)), p] @ S[len(kp) :]

    def within(p, l):
        x, y = p[:, 0], p[:, 1]
        c = np.zeros(len(p), bool)
        for (x0, y0), (x1, y1) in zip(l, np.roll(l, -1, 0)):
            c ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-15) + x0)
        return c

    lo, hi = a.min(0), a.max(0)
    g = q.get('grid', 0.016) / (2 * np.median(dist))
    X, Y = np.meshgrid(np.arange(lo[0], hi[0], g), np.arange(lo[1], hi[1], g * 0.866))
    X[1::2] += g / 2
    X -= X[0][np.abs(X[0]).argmin()]
    p = np.stack([X.ravel(), Y.ravel()], 1)
    gap = np.minimum(np.linalg.norm(p[:, None] - a[None], axis=2).min(1), np.linalg.norm(p[:, None] - b[None], axis=2).min(1))
    p = p[within(p, a) & ~within(p, b) & (gap > 0.6 * g)]
    al = np.r_[a, b, p]
    n, k = len(a), len(b)
    edges = [(i, (i + 1) % n) for i in range(n)] + [(n + i, n + (i + 1) % k) for i in range(k)]
    vo, _, fo, orig, *_ = delaunay_2d_cdt([tuple(x) for x in al], edges, [], 0, 1e-7, True)
    at = np.array([x[0] if x else -1 for x in orig])
    assert (at >= 0).all(), 'tailor: two rims cross'
    vo = np.array([tuple(x) for x in vo])
    fo = [f for f in fo if len(f) == 3]
    c = np.array([vo[f].mean(0) for f in fo])
    ok = within(c, a) & ~within(c, b)
    new = np.r_[R, o + back(p) * far(p)[:, None]]
    V2 = np.r_[V, new]
    name = np.r_[np.array(rim), np.arange(len(new)) + len(V)]
    add = []
    for f, t in zip(fo, ok):
        if t:
            f = [int(name[at[i]]) for i in f]
            P = V2[f]
            add.append(f if np.cross(P[1] - P[0], P[2] - P[0]) @ (P.mean(0) - o) > 0 else f[::-1])
    print('tailor: new points', len(new), 'new faces', len(add))
    F2 = kept + add
    used = sorted({i for f in F2 for i in f})
    m = {a: i for i, a in enumerate(used)}
    return V2[used], [[m[i] for i in f] for f in F2], np.array(used)
