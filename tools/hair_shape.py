"""Shapes of wigs and the bald head they sit on."""

import sys, functools, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.raster import Body

EAR = dict(x=0.088, z=[-0.075, -0.004], down=0.125)  # outside this box, from the middle and from the top of the head, there is no ear


def middle(top, y):
    """The point inside the head that hair is measured from: the middle of the skull, and below it the axis of the neck."""
    return np.stack([0 * y, np.minimum(top - 0.105, y), 0 * y - 0.014], -1)


@functools.cache
def head(b, ears=False):
    """Top of the head, its vertices, and its triangles without the ears."""
    B = Body(f'{b}_casual')
    H = B.d['ishead'][B.T].all(1)
    X = B.V[B.T]
    ear = (
        (np.abs(X[..., 0]) > EAR['x']) & (X[..., 2] > EAR['z'][0]) & (X[..., 2] < EAR['z'][1]) & (X[..., 1] < B.V[:, 1].max() - EAR['down'])
    ).any(1)
    return B.V[:, 1].max(), B.V, B.T[H & (ears | ~ear)]


def skull(b):
    """Points of the head that hair has to cover, in front, above and behind the ears, and the top of the ear."""
    top, V, T = head(b)
    H = V[np.unique(T)]
    y = top - H[:, 1]
    k = (y < 0.05) | ((y < 0.13) & (H[:, 2] < -0.03)) | ((y < 0.10) & (H[:, 2] < 0.02)) | ((y < 0.19) & (H[:, 2] < -0.07))
    return dict(points=H[k], middle=middle(top, H[k][:, 1]), ear=np.array([0, top - 0.133, -0.015]))


def turn(f):
    """The matrix of a fit: from the frame of the drawings to metres, for row vectors."""
    t = np.radians(f['tilt'])
    return (
        np.diag([f['scale'], f['scale'], f['scale'] * f['stretch_z']])
        @ np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]).T
    )


@functools.cache
def skin(b, ears=False):
    """How far the skin is from middle() in a direction: a function of the angle round the head and the height (angle upwards above the middle, metres/.105 below it)."""
    import trimesh
    from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter

    top, V, H = head(b, ears)
    cy = top - 0.105
    nu, nv, lo, hi = 180, 120, -1.7, np.pi / 2 - 0.01
    v, u = np.mgrid[0:nv, 0:nu]
    e = lo + v * (hi - lo) / (nv - 1)
    f = u / nu * 2 * np.pi
    ce = np.cos(np.maximum(e, 0))
    D = np.stack([ce * np.sin(f), np.sin(np.maximum(e, 0)), ce * np.cos(f)], -1).reshape(-1, 3)
    O = middle(top, cy + np.minimum(e, 0).ravel() * 0.105)
    loc, i, _ = trimesh.Trimesh(V, H, process=False).ray.intersects_location(O, D, multiple_hits=True)
    r = np.zeros(len(D))
    np.maximum.at(r, i, np.linalg.norm(loc - O[i], axis=1))
    r = np.pad(np.pad(r.reshape(nv, nu), ((0, 0), (20, 20)), 'wrap'), ((20, 20), (0, 0)), 'edge')
    r = r[tuple(distance_transform_edt(r == 0, return_indices=True)[1])]
    r = maximum_filter(r, 5) if ears else r
    r = np.maximum(r, gaussian_filter(r, 1.0)).astype(np.float32)
    col = lambda a: (a + 20).astype(np.float32).reshape(-1, 1)
    return lambda round_, e: cv2.remap(
        r, col(round_ / (2 * np.pi) % 1 * nu), col(np.clip((e - lo) / (hi - lo) * (nv - 1), 0, nv - 1)), 1
    ).ravel()


def around(top, W):
    """Points as offsets from the middle, and their angle round the head and height for skin()."""
    q = W - middle(top, W[:, 1])
    up = W[:, 1] - top + 0.105
    return q, np.arctan2(q[:, 0], q[:, 2]), np.where(up > 0, np.arctan2(up, np.hypot(q[:, 0], q[:, 2])), up / 0.105)


def onto(b, W, lift):
    """Points moved along their direction from the middle until they lie lift above the skin."""
    top = head(b)[0]
    q, f, e = around(top, W)
    n = np.linalg.norm(q, axis=1)
    return W + q / n[:, None] * (skin(b)(f, e) + lift - n)[:, None], q / n[:, None]


def lay(W, T, boxes, gap=0.001):
    """Lays a lock that stands off on the hair below it: [[u0, u1, v0, v1], …] on the unrolled sheet of hair_ink, for both sides. Each point goes inwards by the empty room that it has below it, less `gap`, and its neighbours follow."""
    if not boxes:
        return W
    import trimesh
    from tools.hair_ink import sheet

    F = np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]])
    E = np.unique(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=0)
    E = np.unique(np.r_[E, E[:, ::-1]], axis=0)
    many = np.maximum(np.bincount(E[:, 0], minlength=len(W)), 1)
    ray = trimesh.Trimesh(W, T, process=False).ray
    for u0, u1, v0, v1 in boxes:
        u, v, _, out = sheet(W)
        u = np.abs(u)
        ramp = np.clip(np.minimum.reduce([u - u0, u1 - u, v - v0, v1 - v]) / 8, 0, 1)
        i = np.nonzero(ramp > 0)[0]
        x, r, t = ray.intersects_location(W[i] - out[i] * 2e-4, -out[i], multiple_hits=True)
        d = np.linalg.norm(x - W[i[r]], axis=1)
        front = (F[t] * out[i[r]]).sum(1) > 0
        free, below = np.zeros(len(W)), np.zeros(len(W), bool)
        for j in range(len(i)):
            k = np.nonzero((r == j) & (d < 0.03))[0]
            a = d[k[front[k]]]
            if len(a):
                b = d[k[~front[k]]]
                b = b[b < a.min()]
                free[i[j]], below[i[j]] = a.min() - (b.max() if len(b) else 0), True
        m = np.maximum(free - gap, 0)
        for _ in range(10):
            near = np.bincount(E[:, 0], m[E[:, 1]], len(W)) / many
            m = np.where(below, (m + near) / 2, near)
        W = W - out * (m * ramp)[:, None]
    return W


def opened(V, T, corner, soft=0.014):
    """Takes away a cap that closes the opening for the face: the fan of triangles round this corner of the raw mesh. What is left of its rim is often folded into teeth, so the rim becomes an even strip along the hair next to it. Second result: which triangles stay."""
    key = np.unique(np.round(V, 5), axis=0, return_inverse=True)[1].ravel()
    K = key[T]
    fan = (K == key[np.linalg.norm(V - corner, axis=1).argmin()]).any(1)
    P = np.zeros((key.max() + 1, 3))
    P[key] = V
    ring = np.intersect1d(K[fan], K[~fan])
    E = np.concatenate([K[~fan][:, a] for a in ([0, 1], [1, 2], [2, 0], [1, 0], [2, 1], [0, 2])])
    beside = {}
    for a in ring:
        n = E[E[:, 0] == a, 1]
        n = n[~np.isin(n, ring)]
        n = n[np.linalg.norm(P[n] - P[a], axis=1) < 0.03]
        if len(n):
            beside[a] = n
    at, hair = np.array(list(beside)), np.array([P[n].mean(0) for n in beside.values()])
    g = np.exp(-0.5 * (np.linalg.norm(hair[:, None] - hair, axis=2) / soft) ** 2)
    rim = (g @ (P[at] - hair)) / g.sum(1, keepdims=True)
    g = g**4
    P[at] = (g @ hair) / g.sum(1, keepdims=True) + rim
    return P[key], ~fan


def pieces_below(W, T, top):
    """The number of the piece each point belongs to when the hair is cut off above the height top."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    same = np.unique(np.round(W, 5), axis=0, return_inverse=True)[1].ravel()
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = same[E[(W[E][..., 1] < top).all(1)]]
    n = same.max() + 1
    return connected_components(coo_matrix((np.ones(len(E)), E.T), (n, n)), False)[1][same]


def hanging(W, T, tip, top):
    """The points of the lock that ends at tip: all that hangs together with it below the height top."""
    lock = pieces_below(W, T, top)
    return (W[:, 1] < top) & (lock == lock[np.linalg.norm(W - tip, axis=1).argmin()])


def strands(W, T, top, wide=0.022, long=0.05):
    """Numbers the thin free locks below the height top: pieces that are hardly anywhere wider than `wide` and at least `long`. 0 for all other hair."""
    lock = pieces_below(W, T, top)
    out = np.zeros(len(W), int)
    for i in np.unique(lock[T[(W[T][..., 1] < top).all(1)]]):
        m = (lock == i) & (W[:, 1] < top)
        P = W[m]
        if len(P) < 8 or np.ptp(P[:, 1]) < long:
            continue
        rows = [P[np.abs(P[:, 1] - y) < 0.006][:, [0, 2]] for y in np.arange(P[:, 1].min(), top, 0.01)]
        size = [np.linalg.norm(np.ptp(r, 0)) for r in rows if len(r) > 2]
        if size and np.percentile(size, 80) < wide:
            out[m] = out.max() + 1
    return out


def drape(b, W, T, c):
    """Long hair hangs clear of every outfit and jacket of this body (back.json, see hair_back.py). The hair behind the body moves as one curtain, by one smooth curve over its height: its inner side comes to hang "gap" behind the shoulder blades and the seat, and no further away than "slack". The locks in front go out over the chest in the same way. Both begin at the height "from". "over" [[[x, y, z] of its tip, y], …] brings single locks from behind the shoulder to the front, from that height down. A collar may stand between the layers of the hair. Second result: the number of the lock in "over" that each point belongs to, 0 for none."""
    from scipy.ndimage import gaussian_filter1d
    from tools.hair_back import hull

    top, gap, slack = c.get('from', 1.68), c.get('gap', 0.01), c.get('slack', 0.035)
    back, front = hull(b)
    far = np.minimum.accumulate([back(W[:, 0], np.maximum(W[:, 1], 1.5 - k * 0.02)) for k in range(34)], 0)[-1] - gap
    out = front(W[:, 0], W[:, 1]) + gap
    ease = lambda q: np.clip(q, 0, 1) ** 2 * (3 - 2 * np.clip(q, 0, 1))
    ahead = ease((W[:, 2] + 0.05) / 0.05)
    parts = [('behind', -1, 1 - ahead, top), ('in front', 1, ahead, top)]
    lock = np.zeros(len(W), int)
    for i, (tip, high) in enumerate(c.get('over', [])):
        k = hanging(W, T, tip, high)
        lock[k] = i + 1
        for p in parts[:2]:
            p[2][k] *= 1 - ease((high - W[k, 1]) / 0.14)
        parts.append(('over the shoulder', 1, k * ease((high - W[:, 1]) / 0.14), high))
    Y = np.arange(1.5, W[:, 1].min() - 0.01, -0.01)
    move = np.zeros(len(W))
    for name, side, part, start in parts:
        room = far - W[:, 2] if side < 0 else W[:, 2] - out
        k = (part > 0.5) & (np.abs(W[:, 0]) < 0.15)
        d = np.full(len(Y), np.nan)
        for i, y in enumerate(Y):
            m = k & (np.abs(W[:, 1] - y) < 0.015)
            if m.sum() > 3:
                r = np.percentile(room[m], 4)
                d[i] = min(r, 0) if side > 0 else r - slack if r > slack else min(r, 0)
        if np.isnan(d).all():
            continue
        h = np.r_[np.arange(top + 0.1, 1.5, -0.01), Y]
        d = np.interp(-Y, -Y[~np.isnan(d)], d[~np.isnan(d)])
        d = gaussian_filter1d(np.r_[d[0] * ease((start - h[: -len(Y)]) / (start - 1.5)), d], 5 if start == top else 4, mode='nearest')
        print('drape %s: %.0f to %.0f mm' % (name, d.min() * 1000, d.max() * 1000))
        move -= side * np.interp(-W[:, 1], -h, d) * part
    return W + move[:, None] * [0, 0, 1], lock


def bones(c, P, joints):
    """{bone: weight of each point} of a wig. Hair goes with the head, and long hair with "falls" [y, y] goes over to the back between these heights. "down_to" names the bone it follows at last, for hair that hangs to the seat: "pelvis"."""
    if 'falls' not in c:
        return {'Head': np.ones(len(P))}
    ease = lambda q: np.clip(q, 0, 1) ** 2 * (3 - 2 * np.clip(q, 0, 1))
    y1, y0 = c['falls']
    left = ease((y1 - P[:, 1]) / (y1 - y0))
    w = {'Head': 1 - left}
    chain = ['spine_03', 'spine_02', 'spine_01', 'pelvis']
    chain = chain[: chain.index(c.get('down_to', 'spine_03')) + 1]
    for a, b in zip(chain, chain[1:]):
        over = ease((joints[a][1] + 0.02 - P[:, 1]) / (joints[a][1] - joints[b][1]))
        w[a], left = left * (1 - over), left * over
    w[chain[-1]] = left
    return w


def clear(b, W, T, gap, ears=False, hug=((0, 1),), front=None, neck=0, w=0.0025, deep=0.035):
    """Lifts hair that lies in the skin, or closer to it than gap, just above it. Layers keep their order, hair further out stays where it is, or comes closer by the share that hug gives for its height [[y, share], …], with front only for hair before that z. Below the height neck, what lies more than 8 mm deep stays there: the inner side of long hair, which would crumple on the neck. Second result: triangles that were in the skin and look inwards."""
    top = head(b)[0]
    q, f, e = around(top, W)
    n = np.linalg.norm(q, axis=1)
    d = n - skin(b, bool(ears))(f, e) - gap
    k = np.interp(W[:, 1], *np.array(hug, float).T)
    k = k if front is None else 1 - (1 - k) * np.clip((W[:, 2] - front) / 0.04, 0, 1)
    a = np.where(d > 0, d * k, d)
    g = np.where(a < 8 * w, w * np.logaddexp(0, a / w) + 0.06 * np.clip(a, -deep, 0), a)
    m = d > np.where(W[:, 1] < neck, -0.008, -deep - gap)
    P = W.copy()
    P[m] += (q / (n[:, None] + 1e-9) * (g - d)[:, None])[m]
    print('lifted out of the skin: %d points, at most %.1f mm' % ((m & (d < 0)).sum(), ((g - d)[m]).max() * 1000 if m.any() else 0))
    X = W[T]
    return P, (d[T] < -0.001).all(1) & (
        ((X.mean(1) - middle(top, X.mean(1)[:, 1])) * np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])).sum(1) < 0
    )


LIFT = dict(
    front=[[-20, 0.012], [10, 0.019], [45, 0.017], [90, 0.015]],
    side=[[-20, 0.010], [10, 0.012], [45, 0.013], [90, 0.015]],
    back=[[-20, 0.012], [10, 0.014], [45, 0.015], [90, 0.015]],
)  # how far a round head of hair stands off the skull, by the angle upwards from the middle


def finer(W, T, UV, tags, gap=0.0008, longest=(0.022, 0.06), ridges=False):
    """Splits edges where the surface curves, so that outlines are round. tags: whole numbers per point, equal at both ends of an edge; the last is 0 on the skull. longest: metres on the skull and elsewhere. ridges: the sharp edges of locks become curves as well."""
    from tools.round_off import once

    F = np.arange(len(T))
    thr = np.full(len(T), 60.0)
    lg = np.where(tags[:, -1] == 0, *longest)
    flag = np.zeros(len(W), bool)
    X = tags.astype(float)
    for g in (gap * 1.6, gap, gap * 0.6)[: 3 if ridges else 2]:
        W, T, UV, F, thr, X, flag, lg = once(W, T, UV, F, thr, X, flag, g, lg, ridges)
    return W, T, UV, np.round(X).astype(int)


def rounded(b, W, T, c, own):
    """Gives a wig a round outline. Its smooth outer surface moves to an even distance from the smoothed skull, everything under it moves along in proportion, and single locks keep the share "keep" of their height above it.
    "volume" is how many metres fuller than combed hair the style is all round, "lift" replaces LIFT in part, "more" adds volume [[direction, half width in degrees, metres], …]. Below the middle of the head the shape goes back to what it was between the depths "fade" [from, to]; locks in front, and with "hangs" all hair, keep the distance they were moved by there. "temple" moves the locks beside the eyes back by so many metres. "whole" [y, y] is a pair of heights: hair below the second moves as one piece with the hair between them that grows in the same direction, so that hanging locks keep the shape of the mesh.
    own numbers the buns and tails: each moves as one piece with the hair it grows from. Points with -1 stay."""
    import trimesh
    from scipy.spatial import cKDTree

    top = head(b)[0]
    low = top - 0.105
    skn = skin(b)
    ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))

    def spot(P):
        q, f, e = around(top, P)
        return (
            q / np.linalg.norm(q, axis=1)[:, None],
            np.stack(
                [np.cos(np.maximum(e, 0)) * np.sin(f), np.where(e > 0, np.sin(np.maximum(e, 0)), e), np.cos(np.maximum(e, 0)) * np.cos(f)],
                1,
            ),
            f,
            e,
            np.linalg.norm(q, axis=1),
        )

    n = 6000
    k = np.arange(n) + 0.5
    h = 1 - k / n * 2.5
    a = k * np.pi * (1 + 5**0.5)
    s = np.sqrt(1 - np.clip(h, 0, 1) ** 2)
    D = np.stack([s * np.sin(a), np.clip(h, 0, 1), s * np.cos(a)], 1)
    O = middle(top, low + np.minimum(h, 0) * 0.105)
    Q = np.stack([D[:, 0], h, D[:, 2]], 1)
    S0 = skn(np.arctan2(D[:, 0], D[:, 2]), np.where(h > 0, np.arcsin(np.clip(h, 0, 1)), h))
    loc, i, _ = trimesh.Trimesh(W, T[(own[T] == 0).all(1)], process=False).ray.intersects_location(O, D, multiple_hits=True)
    R = np.zeros(n)
    np.maximum.at(R, i, np.linalg.norm(loc - O[i], axis=1))
    hit = R > 0
    seen, every = cKDTree(Q[hit]), cKDTree(Q)
    L = {**LIFT, **c.get('lift', {})}
    full = lambda e: c.get('volume', 0) * np.interp(np.degrees(e), (-40, 0, 40), (0.5, 0.8, 1))

    def soft(tree, val, X, w, k):
        d, j = tree.query(X, k=k, workers=4)
        g = np.exp(-0.5 * ((d**2 - d[:, :1] ** 2) / w**2))
        return (val[j] * g).sum(1) / g.sum(1)

    def outer(X, f, e):
        """The smooth outer surface as it is, and as it should be."""
        g = [np.interp(np.degrees(e), *np.array(L[k], float).T) + full(e) for k in ('front', 'side', 'back')]
        u = np.cos(f)
        G = soft(every, S0, X, 0.22, 400) + np.where(u > 0, g[0] * u * u, g[2] * u * u) + g[1] * (1 - u * u)
        for d, w, m in c.get('more', []):
            v = np.array(d, float)
            G = G + m * np.exp(
                -0.5 * (np.degrees(np.arccos(np.clip(X @ v / np.linalg.norm(X, axis=1) / np.linalg.norm(v), -1, 1))) / w) ** 2
            )
        sk = skn(f, e)
        return sk, soft(seen, R[hit], X, c.get('soft', 0.10), 120), np.maximum(G, sk + 0.006)

    d, X, f, e, r = spot(W)
    sk, Rs, G = outer(X, f, e)
    o = r - Rs
    s0 = np.minimum(sk, Rs - 0.004)
    t = (r - s0) / (Rs - s0)  # a wig may lie in the skull with its whole surface
    q = ease((o + 0.028) / 0.016)
    new = np.where(r < s0, r + sk - s0, q * (G + c.get('keep', 0.35) * o) + (1 - q) * (sk + t * (G - sk)))
    y0, y1 = c.get('fade', [0.02, 0.10])
    deep = low - W[:, 1]
    w = 1 - ease((deep - y0) / (y1 - y0))
    move = d * ((new - r) * w)[:, None]
    C = W.copy()
    C[:, 1] = np.maximum(C[:, 1], low)
    dc, Xc, fc, ec, _ = spot(C)
    sc, Rc, Gc = outer(Xc, fc, ec)
    q = ease(deep / 0.03) * (1.0 if c.get('hangs') else ease((W[:, 2] + 0.01) / 0.04))
    move = (
        move * (1 - q)[:, None] + dc * ((Gc - Rc) * np.where(Gc < Rc, np.clip((r - sk) / np.maximum(Rc - sc, 0.004), 0, 1), 1) * q)[:, None]
    )
    P = W + np.where((own < 0)[:, None], 0, move)
    for i in np.unique(own[own > 0]):
        m = own == i
        near = (r - Rs)[m]
        root = near < max(0.02, near.min() + 0.02)
        q = np.clip(near / 0.012, 0, 1)[:, None]
        P[m] = P[m] * (1 - q) + (W[m] + (d * ((G - Rs) * w)[:, None])[m][root].mean(0)) * q
    if 'temple' in c:
        q = ease((np.abs(W[:, 0]) - 0.045) / 0.035) * ease((top - 0.03 - W[:, 1]) / 0.10) * ease((W[:, 2] + 0.01) / 0.06) * (own == 0)
        P[:, 2] -= c['temple'] * q
    if 'whole' in c:
        y1, y0 = c['whole']
        m = np.nonzero((own == 0) & (W[:, 1] < y1) & (W[:, 1] > y0) & (r > Rs - 0.012))[0]
        g = np.exp(-0.5 * (((f[:, None] - f[m] + np.pi) % (2 * np.pi) - np.pi) / 0.35) ** 2)
        mean = g @ (P - W)[m] / (g.sum(1, keepdims=True) + 1e-9)
        q = (ease((y1 - W[:, 1]) / (y1 - y0)) * (own == 0))[:, None]
        P = P * (1 - q) + (W + mean) * q
    print('rounded: outline moved by %.0f to %.0f mm' % ((new - r).min() * 1000, (new - r).max() * 1000))
    return P


def poking(W, T, mid, near=0.012):
    """Triangles of the inner side that stick out through the outer side: they look at the head, no hair is beside them, and hair that looks outwards is right behind them."""
    import trimesh

    X = W[T]
    m = X.mean(1)
    n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    s = np.sign(m[:, :1]) * [1.0, 0, 0]
    o = m - mid
    o[m[:, 1] < mid[1], 1] = 0
    k = np.nonzero(((n * s).sum(1) < 0) & ((n * o).sum(1) < 0) & (np.linalg.norm(o, axis=1) < 0.16))[0]
    ray = trimesh.Trimesh(W, T, process=False).ray
    k = k[~ray.intersects_any(m[k] + s[k] * 0.0005, s[k])]
    out = np.zeros(len(T), bool)
    if len(k):
        at, i, t = ray.intersects_location(m[k] - s[k] * 0.0002, -s[k], multiple_hits=False)
        ok = (np.linalg.norm(at - m[k][i], axis=1) < near) & ((n[t] * s[k][i]).sum(1) > 0)
        out[k[i[ok]]] = True
    return out


def braid(W, T, q, size=2048):
    """A braid that lies on the hair, for a side where the mesh has none. All points are [u, v] of the sheet in hair_ink.py: "edge" is its outline, "folds" are the lines between its strands, and between them each strand rises round by "high" millimetres. Returns points, triangles and their places in the picture: a strip on the right that is q["strip"] of its width, which the rest of the wig has to leave free."""
    import cv2
    from scipy.spatial import Delaunay, cKDTree
    from tools import hair_ink as ink

    def along(p, step):
        p = np.array(p, float)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        a = np.linspace(0, t[-1], max(2, int(round(t[-1] / step)) + 1))
        return np.stack([np.interp(a, t, x) for x in p.T], 1)

    edge = along(ink.curve([*q['edge'], q['edge'][0]], 6), 3)[:-1]
    folds = np.concatenate([along(ink.curve(f, 6), 3) for f in q['folds']])
    lo, hi = edge.min(0), edge.max(0)
    G = np.stack(np.meshgrid(np.arange(lo[0], hi[0], 3.5), np.arange(lo[1], hi[1], 3.5)), -1).reshape(-1, 2)
    G[:, 0] += 1.75 * (np.round((G[:, 1] - lo[1]) / 3.5) % 2)
    ring = np.float32(edge)
    within = lambda p: np.array([cv2.pointPolygonTest(ring, (float(x), float(y)), True) for x, y in p])
    G = G[(within(G) > 1.5) & (cKDTree(folds).query(G)[0] > 1.6)]
    folds = folds[within(folds) > 1.5]
    P = np.r_[edge, folds, G]
    I = Delaunay(P).simplices
    I = I[within(P[I].mean(1)) > 0]
    x, y = P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]
    I[x[:, 0] * y[:, 1] < x[:, 1] * y[:, 0]] = I[x[:, 0] * y[:, 1] < x[:, 1] * y[:, 0]][:, ::-1]
    d = np.clip(cKDTree(np.r_[edge, folds]).query(P)[0] / q.get('round', 9), 0, 1)
    box = [lo[0] - 30, hi[0] + 30, lo[1] - 30, hi[1] + 30]
    Z = ink.outer(W, T, box)[0]
    g = lambda a: cv2.GaussianBlur(a, (0, 0), 5 * ink.S)
    Z = g(Z) / np.maximum(g((Z > 0).astype(np.float32)), 1e-3)
    up = 1 + q.get('high', 6) * np.sqrt(1 - (1 - d) ** 2)
    up[: len(edge)] = -2  # the edge lies in the hair
    far = ink.look(Z, *ink.put(box, *P.T)) + up
    e = np.maximum(P[:, 1] - ink.LOW, 0) / ink.R
    a = P[:, 0] / ink.R
    X = (
        np.stack([far * np.cos(e) * np.sin(a), np.minimum(P[:, 1], ink.LOW) + far * np.sin(e), far * np.cos(e) * np.cos(a) + ink.AXIS], 1)
        / 1000
    )
    way = np.linalg.eigh(np.cov(P.T))[1]
    Q = P @ way
    Q -= Q.min(0)
    wide = q['strip'] - 12 / size
    k = min(wide / Q[:, 0].max(), 0.98 / Q[:, 1].max())
    return X, I, (Q * k + [1 - q['strip'] + 6 / size, 0.01])[I]


def scalp(b, low, lift=0.0012):
    """The top of the head down to low metres below it, lifted a little: dark roots under a wig, so no gap between two locks shows skin."""
    top, V, T = head(b)
    T = T[(V[T][..., 1] > top - low).all(1)]
    u, i = np.unique(T, return_inverse=True)
    P = V[u]
    q = P - middle(top, P[:, 1])
    return P + q / np.linalg.norm(q, axis=1, keepdims=True) * lift, i.reshape(-1, 3)
