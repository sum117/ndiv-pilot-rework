"""Shapes of wigs and the bald head they sit on."""

import functools, hashlib, os, sys, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.raster import Body

EAR = dict(x=0.088, z=[-0.075, -0.004], down=0.125)  # outside this box, from the middle and from the top of the head, there is no ear


def middle(top, y):
    """The point inside the head that hair is measured from: the middle of the skull, and below it the axis of the neck."""
    return np.stack([0 * y, np.minimum(top - 0.105, y), 0 * y - 0.014], -1)


@functools.lru_cache(maxsize=None)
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


@functools.lru_cache(maxsize=None)
def _skin_grid(b, ears=False):
    import trimesh
    from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter

    nu, nv, lo, hi = 180, 120, -1.7, np.pi / 2 - 0.01
    h = hashlib.sha256(open(__file__, 'rb').read())
    h.update(open(f'work/body/{b}_casual.npz', 'rb').read())
    h.update(f'{ears}'.encode())
    cf = f'work/cache/hair_skin_{h.hexdigest()[:20]}.npy'
    if os.path.exists(cf):
        return np.load(cf)
    top, V, H = head(b, ears)
    cy = top - 0.105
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
    os.makedirs('work/cache', exist_ok=True)
    tmp = f'{cf}.{os.getpid()}.npy'
    np.save(tmp, r)
    os.replace(tmp, cf)
    return r


def skin(b, ears=False):
    """How far the skin is from middle() in a direction: a function of the angle round the head and the height (angle upwards above the middle, metres/.105 below it)."""
    nu, nv, lo, hi = 180, 120, -1.7, np.pi / 2 - 0.01
    r = _skin_grid(b, ears)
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


def clear(b, W, T, gap, ears=False, hug=((0, 1),), front=None, w=0.0025, deep=0.035):
    """Lifts hair that lies in the skin, or closer to it than gap, just above it. Layers keep their order, hair further out stays where it is, or comes closer by the share that hug gives for its height [[y, share], …], with front only for hair before that z. Second result: triangles that were in the skin and look inwards."""
    top = head(b)[0]
    q, f, e = around(top, W)
    n = np.linalg.norm(q, axis=1)
    d = n - skin(b, bool(ears))(f, e) - gap
    k = np.interp(W[:, 1], *np.array(hug, float).T)
    k = k if front is None else 1 - (1 - k) * np.clip((W[:, 2] - front) / 0.04, 0, 1)
    a = np.where(d > 0, d * k, d)
    g = np.where(a < 8 * w, w * np.logaddexp(0, a / w) + 0.06 * np.clip(a, -deep, 0), a)
    m = d > -deep - gap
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


def finer(W, T, UV, tags, gap=0.0008, longest=(0.022, 0.06)):
    """Splits edges where the surface curves, so that outlines are round. tags: whole numbers per point, equal at both ends of an edge; the last is 0 on the skull. longest: metres on the skull and elsewhere."""
    from tools.round_off import once

    F = np.arange(len(T))
    thr = np.full(len(T), 60.0)
    lg = np.where(tags[:, -1] == 0, *longest)
    flag = np.zeros(len(W), bool)
    X = tags.astype(float)
    for g in (gap * 1.6, gap):
        W, T, UV, F, thr, X, flag, lg = once(W, T, UV, F, thr, X, flag, g, lg)
    return W, T, UV, np.round(X).astype(int)


def rounded(b, W, T, c, own):
    """Gives a wig a round outline. Its smooth outer surface moves to an even distance from the smoothed skull, everything under it moves along in proportion, and single locks keep the share "keep" of their height above it.
    "volume" is how many metres fuller than combed hair the style is all round, "lift" replaces LIFT in part, "more" adds volume [[direction, half width in degrees, metres], …]. Below the middle of the head the shape goes back to what it was between the depths "fade" [from, to]; locks in front, and with "hangs" all hair, keep the distance they were moved by there. "temple" moves the locks beside the eyes back by so many metres.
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
    q = ease(deep / 0.03) * (1.0 if c.get('hangs') else ease((W[:, 2] + 0.01) / 0.04))
    below = q > 0
    if below.any():
        C = W[below].copy()
        C[:, 1] = low
        dc, Xc, fc, ec, _ = spot(C)
        sc, Rc, Gc = outer(Xc, fc, ec)
        qb = q[below]
        move[below] = (
            move[below] * (1 - qb)[:, None]
            + dc * ((Gc - Rc) * np.where(Gc < Rc, np.clip((r[below] - sk[below]) / np.maximum(Rc - sc, 0.004), 0, 1), 1) * qb)[:, None]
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


def scalp(b, low, lift=0.0012):
    """The top of the head down to low metres below it, lifted a little: dark roots under a wig, so no gap between two locks shows skin."""
    top, V, T = head(b)
    T = T[(V[T][..., 1] > top - low).all(1)]
    u, i = np.unique(T, return_inverse=True)
    P = V[u]
    q = P - middle(top, P[:, 1])
    return P + q / np.linalg.norm(q, axis=1, keepdims=True) * lift, i.reshape(-1, 3)
