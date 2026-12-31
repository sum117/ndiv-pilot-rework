"""The lowered shoulder. Skinning a T-pose arm down swells the shoulder and the upper arm. Here the drawn trunk and the drawn arm stay as they are: two solids,
the arm turned down about its joint, melted together. The skinned mesh is then laid onto that solid, so the outline is the drawing's own."""

import numpy as np, igl, hashlib, os

S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def smin(a, b, k):
    h = np.maximum(0, k - np.abs(a - b)) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def weld(V, T):
    u, i = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    T = i.ravel()[T]
    return u, T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]


def capped(V, T):
    """Closes every open edge loop with a fan."""
    V, T = weld(V, T)
    d = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    has = {tuple(e) for e in d}
    nx = {b: a for a, b in d if (b, a) not in has}
    V = list(V)
    T = list(map(tuple, T))
    while nx:
        a = next(iter(nx))
        l = [a]
        while l[-1] in nx:
            l.append(nx.pop(l[-1]))
        l = l[:-1] if l[0] == l[-1] else l
        c = len(V)
        V.append(np.mean([V[i] for i in l], 0))
        T += [(l[i], l[(i + 1) % len(l)], c) for i in range(len(l))]
    return np.array(V), np.array(T, np.int64)


def dist(V, T):
    return lambda P: igl.signed_distance(np.ascontiguousarray(P), V, T, sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]


def tailored(arm, ball, trunk, cfg):
    """A jacket's shoulder: a stiff pad runs straight from the collar to the shoulder's edge, and the sleeve falls from there. pad: [x, y, z] of both ends of its middle, r its half height, flat how much wider it is than high. fall: two points [x, y] of the sleeve's outer line."""
    q = cfg['pad']
    a, b = (np.array(q[k], float) for k in ('from', 'to'))
    g = np.array([1, 1, 1 / q['flat']])
    a, b = a * g, b * g
    u = b - a
    (x0, y0), (x1, y1) = q['fall']
    n = np.array([y0 - y1, x1 - x0, 0.0])
    n /= np.linalg.norm(n)
    m = q.get('melt', 0.012)

    def pad(P):
        X = P * g
        t = np.clip((X - a) @ u / (u @ u), 0, 1)
        return np.linalg.norm(X - a - t[:, None] * u, axis=1) - q['r']

    under = lambda P: (P - [x0, y0, 0]) @ n  # nothing of the arm stands out over this line near the shoulder; further down it opens
    limb = lambda P: smax(smin(arm(P), ball(P), cfg['melt']), under(P) - 0.5 * np.maximum(0, y1 - P[:, 1]), q.get('soft', 0.02))
    return lambda P: smin(smin(limb(P), trunk(P), cfg['melt']), pad(P), m)


def lay(*a):
    """The result is kept under a name made from everything that goes in, because each tool that needs a pilot asks for it."""
    k = hashlib.sha256(
        open(__file__, 'rb').read()
        + b''.join(
            x.tobytes()
            if isinstance(x, np.ndarray)
            else repr([np.asarray(y).tolist() for y in x] if isinstance(x, tuple) else sorted(x.items())).encode()
            for x in a
        )
    ).hexdigest()[:20]
    f = f'work/cache/shoulder_{k}.npy'
    if os.path.exists(f):
        return np.load(f)
    r = laid(*a)
    os.makedirs('work/cache', exist_ok=True)
    t = f'{f}.{os.getpid()}.npy'
    np.save(t, r)
    os.replace(t, f)
    return r


def laid(V0, Vtrunk, Vskin, T, turn, joint0, cfg, skip):
    """V0: the T-pose. Vtrunk: the same mesh with only trunk and collarbone moved. Vskin: skinned, arms down. turn: the arm's 4x4 move. One side at a time, +x."""
    out = Vskin.copy()
    for sg in (1, -1):
        m = np.array([sg, 1, 1])
        T_ = T if sg > 0 else T[:, ::-1]
        A0, At, As = V0 * m, Vtrunk * m, Vskin * m
        j0 = joint0
        body = T_[~skip[T_].any(1) & (A0[T_][:, :, 1].min(1) > 1.0)]
        at = j0[0]
        M = turn[0 if sg > 0 else 1]
        D = np.diag([sg, 1, 1, 1.0])
        M = np.linalg.inv(D @ M @ D)
        td, ad = dist(*capped(At, body)), dist(*capped(A0, body))
        rd = cfg['round']
        trunk = lambda P: smax(td(P), P[:, 0] - at, rd)
        arm = lambda P: (lambda q: smax(ad(q), at - q[:, 0], rd))(P @ M[:3, :3].T + M[:3, 3])
        J = np.linalg.inv(M)[:3, :3] @ j0 + np.linalg.inv(M)[:3, 3]
        rad = np.array(cfg['ball'])
        ball = lambda P: (lambda q: (np.linalg.norm(q / rad, axis=1) - 1) * rad.min())(P - J - np.array(cfg.get('ball_at', [0, 0, 0])))
        F = lambda P: smin(smin(arm(P), ball(P), cfg['melt']), trunk(P), cfg['melt'])
        if 'pad' in cfg:
            F = tailored(arm, ball, trunk, cfg)
        r = np.linalg.norm(As - J, axis=1)
        w = (1 - S(cfg['reach'][0], cfg['reach'][1], r)) * S(cfg['inner'][0], cfg['inner'][1], As[:, 0]) * ~skip
        i = np.nonzero(w > 0)[0]
        w = w[i]
        P = As[i].copy()
        e = np.concatenate([body[:, [0, 1]], body[:, [1, 2]], body[:, [2, 0]]])
        at_ = {k: n for n, k in enumerate(i)}
        _, wi = np.unique(np.round(A0, 6), axis=0, return_inverse=True)
        wi = wi.ravel()
        ed = [(at_[a], b) for a, b in np.r_[e, e[:, ::-1]] if a in at_]
        a_, b_ = np.array(ed).T
        Q = As.copy()
        h = 2e-3
        for k in range(cfg.get('rounds', 14)):
            G = np.stack([(F(P + h * np.eye(3)[c]) - F(P - h * np.eye(3)[c])) / (2 * h) for c in range(3)], 1)
            f = F(P)
            n = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-9)
            P = P - (n * f[:, None] * w[:, None]) / np.maximum(np.linalg.norm(G, axis=1), 0.5)[:, None]
            if k < cfg.get('rounds', 14) - 2:  # neighbours move alike along the surface, so the painted seams keep their line
                Q[:] = 0
                Q[i] = P - As[i]
                m_ = np.zeros_like(P)
                c = np.zeros(len(P))
                np.add.at(m_, a_, Q[b_])
                np.add.at(c, a_, 1)
                L = m_ / np.maximum(c, 1)[:, None] - Q[i]
                L -= n * (L * n).sum(1, keepdims=True)
                P = P + L * 0.5 * w[:, None]
        Q = As.copy()
        Q[i] = P
        g = np.zeros_like(Q)
        c = np.zeros(len(Q))
        np.add.at(g, wi, Q)
        np.add.at(c, wi, 1)
        near = np.isin(wi, wi[i])
        Q[near] = (g[: wi.max() + 1] / np.maximum(c[: wi.max() + 1], 1)[:, None])[wi][near]
        k = As[:, 0] > 0.02
        out[k] = (Q * m)[k]
    return out
