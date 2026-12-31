"""Paints a wig and places it on the skull. paint_hair.py female_hair_ponytail
A wig with "flows" gets strands that follow them. Every other wig takes locks, sheen and shade from its four drawings, and the computed parts of a composed wig are painted along their own shape. With "place" as second word only the place and shape change, the picture stays."""

import sys, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.raster import Body, raster
from tools.viewmap import nearest_fill
from tools.export_glb import corner_normals, weld
from tools.hair_compose import TIE, STRAND, LOCK, CAP
from tools import project, hair_flows, hair_drawing, hair_shape

S = hair_flows.S


def tones(c):
    """The flat tones round the colour a style has in the game ("color"): shade, line and sheen keep its hue."""
    L, a, b = cv2.cvtColor(np.float32([[[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)]]]), cv2.COLOR_RGB2LAB)[0, 0]
    f = lambda l, k: cv2.cvtColor(np.float32([[[l, a * k, b * k]]]), cv2.COLOR_LAB2RGB)[0, 0] * 255.0
    return dict(
        base=f(L, 1),
        shade=f(L * (0.62 + 0.0016 * L), 0.95),
        line=f(L * (0.32 + 0.0018 * L), 0.8),
        light=f(L + 12 + 0.05 * L, 0.9),
        tie=np.array([30.0, 30, 36]),
        tie_light=np.array([52.0, 52, 61]),
    )


def pieces(V, T):
    p = np.arange(len(V))

    def find(a):
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    for t in T:
        p[find(t[0])] = find(t[1])
        p[find(t[1])] = find(t[2])
    return np.array([find(i) for i in range(len(V))])


def depth(V, T, vn):
    """How deep each point sits between its neighbours."""
    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    cav = np.zeros(len(V))
    cnt = np.zeros(len(V))
    for a, q in ((E[:, 0], E[:, 1]), (E[:, 1], E[:, 0])):
        d = V[q] - V[a]
        np.add.at(cav, a, ((d * vn[a]).sum(1) / (np.linalg.norm(d, axis=1) + 1e-9)))
        np.add.at(cnt, a, 1)
    return cav / np.maximum(cnt, 1)


def loose(c, V, comp, made):
    """Numbers the buns and tails, 0 for the hair on the skull: "leave" in "round" is "tail" (with its tie), the parts of a composed wig, or [point, direction] in the frame of the drawings for all that lies beyond that plane."""
    q = c.get('round', {}).get('leave')
    own = np.zeros(len(V), int)
    if q == 'tail':
        tail, info = hair_flows.tailpiece(comp, V)
        lo, hi = np.array(c['tie_box'])
        own[np.isin(comp, [tail] + [k for k in info if (info[k][0] > lo - 0.01).all() and (info[k][1] < hi + 0.01).all()])] = 1
    elif q and isinstance(q[0], int):
        own[np.isin(made['part'], q)] = 1
    elif q:
        own[(V - q[0]) @ np.array(q[1], float) > 0] = 1
    own = np.where((own > 0) & (V[:, 0] > 0), 2, own) if own.any() and (np.abs(V[own > 0, 0]) > 0.01).all() else own
    return own if made is None or (made['kind'] == LOCK).all() else np.where(made['kind'] == LOCK, -1, own)


def place(V, c, comp, made):
    f = c['fit']
    W = (V - [0, f['pivot_y'], 0]) @ hair_shape.turn(f) + f['move']
    o = f.get('tail_out')  # hangs clear of collars and hoods: metres backwards, growing from y 'from' down to 'to'
    if o:
        m = comp == hair_flows.tailpiece(comp, V)[0]
        q = np.clip((o['from'] - W[:, 1]) / (o['from'] - o['to']), 0, 1)
        W[m, 2] -= (o['by'] * q * q * (3 - 2 * q))[m]
    for h in f.get(
        'hang', []
    ):  # the same for the named parts of a composed wig or all hair behind z, which may also hang shorter and further out
        m = (W[:, 2] < h.get('z', 9)) & (np.isin(made['part'], h['parts']) if 'parts' in h else True)
        d = np.maximum(h['from'] - W[m, 1], 0)
        q = np.clip(d * h.get('shorten', 1) / (h['from'] - h['to']), 0, 1)
        q = q * q * (3 - 2 * q)
        W[m] += np.stack([np.sign(W[m, 0]) * q * h.get('out', 0), d * (1 - h.get('shorten', 1)), -q * h.get('back', 0)], 1)
    return W


def settle(name, W, T, UV, c, comp, own):
    """The round outline, and nothing in the skin. The mesh becomes finer on the way."""
    f = c['fit']
    W, T, UV, tag = hair_shape.finer(W, T, UV, np.stack([comp, own], 1))
    comp, own = tag.T
    W = hair_shape.rounded(project.split(name)[0], W, T, c['round'], own) if 'round' in c else W
    W, sunk = (
        hair_shape.clear(project.split(name)[0], W, T, f['clear'], f.get('over_ears'), f.get('hug', ((0, 1),)), f.get('hug_front'))
        if 'clear' in f
        else (W, np.zeros(len(T), bool))
    )
    return W, T, UV, comp, own, sunk


unit = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def inside(W, T, mid):
    """Triangles that look towards the head and have hair beside them. Below its middle only their direction round the neck counts."""
    import trimesh

    X = W[T]
    m = X.mean(1)
    out = np.sign(m[:, :1]) * [1, 0, 0]
    o = m - mid
    o[m[:, 1] < mid[1], 1] = 0
    r = np.linalg.norm(o, axis=1)
    i = np.nonzero(((o * unit(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]))).sum(1) < -0.3 * r) & (r < 0.14))[0]
    k = np.zeros(len(T), bool)
    k[i[trimesh.Trimesh(W, T, process=False).ray.intersects_any(m[i] + out[i] * 0.0005, out[i])]] = True
    return k


def woven(C, al, ro, n):
    """A braid: dark where a strand goes under, lines along it, a glint on top of each bulge."""
    g = lambda a: np.sign(a) * np.abs(a) ** 0.5
    q = np.maximum(np.sin(2 * np.pi * al) * g(-n[:, 2]), np.sin(np.pi * al) * g(-n[:, 0]))
    f = (al * 2) % 1
    c = C['base'] + (C['shade'] - C['base']) * np.maximum(S((0.42 - q) / 0.10 + 0.5), S((np.abs(ro) - 0.80) / 0.06))[:, None]
    for r, w, a, b in ((-0.42, 0.10, 0.05, 0.62), (0.05, 0.07, 0.40, 1.0), (0.45, 0.10, 0.10, 0.70)):
        t = np.clip((f - a) / (b - a), 0, 1)
        c = (
            c
            + (C['shade'] - c)
            * S((w * np.sin(np.pi * t) ** 0.8 - np.abs(ro - r - 0.12 * (f - 0.5))) / 0.03 + 0.5)[:, None]
            * (np.abs(t - 0.5) < 0.499)[:, None]
        )
    g = 0.085 * (1 - np.abs(((ro + 0.05) * 2.2) % 1 * 2 - 1) * 0.9)
    c = c + (C['light'] - c) * (S((g - np.abs(f - 0.46)) / 0.02 + 0.5) * (np.abs(ro + 0.05) < 0.45))[:, None]
    return c + (C['line'] - c) * S((0.10 - q) / 0.10 + 0.5)[:, None]


def swept(C, al, ro, out):
    """A lock combed over the head: shade at the root, the tip and one side, lines that taper along it, a jagged glint. The whole part of al is the number of the lock."""
    i = np.floor(al + 1e-6).astype(int)
    t = np.clip(al - i, 0, 1)
    R = np.random.RandomState(4).rand(999, 8)[i % 999]
    wave = lambda k: 0.10 * np.sin(4 * t + 6.28 * R[:, k])
    c = np.repeat(C['base'][None], len(al), 0)
    c = (
        c
        + (C['shade'] - c)
        * np.maximum.reduce(
            [
                S((0.05 + 0.05 * R[:, 0] * (1 - np.abs(ro)) - t) / 0.02 + 0.5),
                S((t - 0.80 - 0.12 * np.abs((ro * 2.5 + R[:, 1]) % 1 * 2 - 1)) / 0.02 + 0.5),
                S((ro * np.where(R[:, 2] > 0.5, 1, -1) + wave(3) - 0.72) / 0.05 + 0.5),
                S((0.25 - out) / 0.2),
            ]
        )[:, None]
    )
    for k, w in ((3, 0.10), (5, 0.075)):
        a = 0.12 + 0.35 * R[:, k]
        q = np.clip((t - a) / (0.35 + 0.25 * R[:, k - 1]), 0, 1)
        c = (
            c
            + (C['shade'] - c)
            * S((w * np.sin(np.pi * q) ** 0.8 - np.abs(ro - (k - 4) * 0.32 - 0.2 * (R[:, k] - 0.5) - wave(k))) / 0.03 + 0.5)[:, None]
            * ((q > 0) & (q < 1) & (R[:, k] > 0.25))[:, None]
        )
    z = np.abs((ro * 1.6 + R[:, 6]) % 1 * 2 - 1)
    g = 0.065 * (0.25 + 0.75 * z)
    c = (
        c
        + (C['light'] - c)
        * (
            S((g - np.abs(t - 0.30 - 0.05 * R[:, 5] - 0.04 * z)) / 0.012 + 0.5) * (np.abs(ro + 0.05) < 0.62) * (out > 0.3) * (R[:, 7] > 0.2)
        )[:, None]
    )
    return c + (C['line'] - c) * S((np.abs(ro) - 0.93) / 0.05 + 0.5)[:, None]


def cropped(C, t, a):
    """Short hair, t from the hairline to the crown, a round the head: jagged shade at the edge, short strokes above it."""
    z = lambda k, o: np.abs((a * k + o) % 1 * 2 - 1)
    i = np.floor(a * 19).astype(int)
    r = np.random.RandomState(7).rand(99, 2)[i % 99]
    q = np.clip((t - 0.30 - 0.45 * r[:, 0]) / 0.22, 0, 1)
    f = np.abs((a * 19) % 1 - 0.5 + 0.5 * (q - 0.5) * (r[:, 1] - 0.5))
    c = (
        C['base']
        + (C['shade'] - C['base'])
        * np.maximum(
            S((0.20 + 0.17 * z(13, 0.3) * z(5, 0) ** 0.5 - t) / 0.03 + 0.5),
            S((0.16 * np.sin(np.pi * q) - f) / 0.06 + 0.5) * (q > 0) * (q < 1),
        )[:, None]
    )
    return c + (C['line'] - c) * S((0.05 + 0.09 * z(23, 0.1) - t) / 0.03 + 0.5)[:, None]


def from_drawing(name, c, C, V, T, W, vn, pos, nrm, ti, w, made, on):
    """Flat tones between the drawn brightness levels, a dark inside, and the hair ties."""
    d = c.get('drawing', {})
    fn = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]))[ti]
    sel = unit((hair_drawing.calm(V, vn, d.get('calm', 0.07))[T[ti]] * w).sum(1))
    sel = np.where(((sel * fn).sum(1) < 0.3)[:, None], fn, sel)
    inn = (inside(W, T, MID) & (made is None or made['part'][T[:, 0]] == 0))[ti]
    L, see = hair_drawing.read(
        lambda v: project.ref(d.get('of', name), v),
        V if made is None else np.where((made['kind'] < LOCK)[:, None], V, V[made['kind'] < LOCK].mean(0)),
        T,
        pos,
        fn,
        sel,
        d,
    )
    L = hair_drawing.fill(L, (see > np.where(L < 45, d.get('dark', 0.06), 0.06)) & ~inn, pos, nrm)
    k = S((nrm[:, 1] - 0.75) / 0.12) * (see < 0.35)
    L = L * (1 - k) + 60 * k
    col = C['line']
    q = np.zeros(on.shape, np.uint8)
    q[on] = 1 + np.digitize(L, [45, 66])
    few = np.zeros(on.shape, bool)
    for v in (1, 2, 3):
        _, l, a, _ = cv2.connectedComponentsWithStats((q == v).astype(np.uint8))
        few |= (a[l, 4] < d.get('specks', 150)) & (q == v)
    Q = np.zeros(on.shape)
    Q[on] = L
    L = np.where(few, nearest_fill(on & ~few, [Q])[0], Q)[on]  # specks take the tone round them
    for a, (lo, hi) in zip(d.get('steps', [31, 52, 66.5]), (('line', 'shade'), ('shade', 'base'), ('base', 'light'))):
        col = col + (C[hi] - C[lo]) * S((L - a) / 5 + 0.5)[:, None]
    col[inn] = C['shade']
    return col


def made_parts(C, col, W, T, nrm, ti, w, made):
    """The colours of the computed parts of a composed wig, over col."""
    k = made['kind'][T[ti][:, 0]]
    g = lambda a: (made[a][T[ti[m]]] * w[m][..., 0]).sum(1)
    m = k == TIE
    q = S((nrm[m, 1] - 0.05) / 0.1)[:, None]
    col[m] = C['tie'] * (1 - q) + C['tie_light'] * q
    m = k == STRAND
    col[m] = woven(C, g('along'), g('round'), nrm[m])
    m = k == CAP
    col[m] = cropped(C, g('along'), g('round'))
    m = k == LOCK
    pos = (W[T[ti[m]]] * w[m]).sum(1)
    col[m] = swept(C, g('along'), g('round'), (nrm[m] * unit(pos - hair_shape.middle(MID[1] + 0.105, pos[:, 1]))).sum(1))
    return col


if __name__ == '__main__':
    name = sys.argv[1]
    N = 2048
    c = project.hair(name)
    body = project.split(name)[0]
    b = Body(name)
    V = b.V
    T = b.T
    UV = b.UV
    C = tones(c['color'])
    comp = pieces(V, T)
    made = np.load(f'work/mesh/{name}.npz') if 'parts' in c else None
    W = place(V, c, comp, made)
    MID = np.array([0, hair_shape.head(body)[0] - 0.105, -0.014])
    if sys.argv[2:] != ['place']:
        I, B, _ = raster(np.stack([UV[..., 0] * N, (1 - UV[..., 1]) * N], -1), (N, N))
        on = I >= 0
        ti = I[on]
        w = B[on][:, :, None]
        pos = (V[T[ti]] * w).sum(1)
        nrm = (b.vn[T[ti]] * w).sum(1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        col = (
            hair_flows.paint(c, C, V, comp, pos, nrm, (depth(V, T, b.vn)[T[ti]] * w[..., 0]).sum(1), comp[T[ti][:, 0]])
            if 'flows' in c
            else from_drawing(name, c, C, V, T, W, b.vn, pos, nrm, ti, w, made, on)
            if made is None or (made['kind'] == 0).any()
            else np.zeros((len(ti), 3))
        )
        if made is not None:
            col = made_parts(C, col, W, T, nrm, ti, w, made)
        img = np.zeros((N, N, 3))
        img[on] = col
        (img,) = nearest_fill(on, [img])
        [
            cv2.imwrite(f'{os.environ.get("LOOK", "work/look")}/{k}{name}.png', np.clip(img, 0, 255)[..., ::-1].astype(np.uint8))
            for k in ('',)
        ]
    W, T, UV, at, own, sunk = settle(name, W, T, UV, c, comp, loose(c, V, comp, made))
    drop = np.isin(at, [k for k in np.unique(comp) if np.ptp(V[comp == k], 0).max() < c.get('drop_pieces', 0)])[T].any(1)
    X = np.c_[np.abs(W[:, 0]), W[:, 1:]]
    for lo, hi in c.get('cut', []):
        drop |= ((X[T] > lo) & (X[T] < hi)).all((1, 2))  # boxes in metres, for both sides
    poke = hair_shape.poking(W, T, MID) if 'round' in c else 0 * sunk
    print('inner side through the outer: %d triangles' % poke.sum())
    drop |= sunk | (poke > 0)
    T, UV = T[~drop], UV[~drop]
    own = (own[T] > 0).any(1)
    if 'scalp' in c:
        k = inside(W, T, MID)
        k = np.nonzero(k)[0][np.argmax(np.abs(np.linalg.det(UV[k][:, 1:] - UV[k][:, :1])))]
        P, I = hair_shape.scalp(body, c['scalp'])
        T = np.r_[T, I + len(W)]
        W = np.r_[W, P]
        UV = np.r_[UV, np.tile(UV[k].mean(0), (len(I), 3, 1))]
        own = np.r_[own, np.zeros(len(I), bool)]
    if c['fit'].get('flip'):
        W = W * [-1, 1, 1]
        T, UV = T[:, ::-1], UV[:, ::-1]  # left and right change places
    No = corner_normals(W, T, np.full(len(T), 70.0))
    P = W[T].reshape(-1, 3)
    Q = UV.reshape(-1, 2) * [1, -1] + [0, 1]
    i, inv = weld(P, No.reshape(-1, 3), Q, None)
    np.savez(
        f'{os.environ.get("HAIR", "work/hair")}/{name}.npz',
        P=P[i],
        N=No.reshape(-1, 3)[i],
        UV=Q[i],
        I=inv.reshape(-1, 3),
        leave=own,
        head=np.array([0, project.body(name)['joints']['head_y'], -0.018 + c['fit']['head_dz']]),
    )
    print(name, 'triangles', len(T), 'vertices', len(i), 'bounds', W.min(0).round(3), W.max(0).round(3))
