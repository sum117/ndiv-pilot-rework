"""Paints a wig and places it on the skull. paint_hair.py female_hair_ponytail
A wig with "flows" gets strands that follow them. Every other wig takes locks, sheen and shade from its four drawings, and the computed parts of a composed wig are painted along their own shape. With "place" as second word only the place and shape change, the picture stays."""

import sys, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.raster import Body, raster
from tools.viewmap import nearest_fill
from tools.export_glb import corner_normals, weld
from tools.hair_compose import TIE, STRAND, LOCK, CAP, HANG
from tools import project, hair_flows, hair_drawing, hair_ink, hair_shape, soft, tailor

S = hair_flows.S


def tones(c):
    """The flat tones round the colour a style has in the game ("color"): they keep its hue. "shades" names any of them as a colour instead."""
    L, a, b = cv2.cvtColor(np.float32([[[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)]]]), cv2.COLOR_RGB2LAB)[0, 0]
    f = lambda l, k: cv2.cvtColor(np.float32([[[l, a * k, b * k]]]), cv2.COLOR_LAB2RGB)[0, 0] * 255.0
    return dict(
        base=f(L, 1),
        shade=f(L * (0.62 + 0.0016 * L), 0.95),
        line=f(L * (0.32 + 0.0018 * L), 0.8),
        light=f(L + 12 + 0.05 * L, 0.9),
        deep=f(L * (0.42 + 0.0016 * L), 0.85),
        root=f(L * (0.48 + 0.0016 * L), 0.9),
        glow=f(L + 20 + 0.09 * L, 0.7),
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
    return own if made is None or (made['kind'] == LOCK).all() else np.where(np.isin(made['kind'], [LOCK, HANG]), -1, own)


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
    ):  # the same for the named parts of a composed wig, or all hair behind z or "ahead" of it, which may also hang shorter or longer and further out
        m = (W[:, 2] < h.get('z', 9)) & (W[:, 2] > h.get('ahead', -9)) & (np.isin(made['part'], h['parts']) if 'parts' in h else True)
        d = np.maximum(h['from'] - W[m, 1], 0)
        q = np.clip(d * h.get('shorten', 1) / (h['from'] - h['to']), 0, 1)
        q = q * q * (3 - 2 * q)
        W[m] += np.stack([np.sign(W[m, 0]) * q * h.get('out', 0), d * (1 - h.get('shorten', 1)), -q * h.get('back', 0)], 1)
    return W


def settle(name, W, T, UV, c, comp, own):
    """The round outline, and nothing in the skin. The mesh becomes finer on the way."""
    f = c['fit']
    W = soft.points(W, c.get('points', []))
    W = soft.bends(W, c.get('bends', []))
    W, T, UV, tag = hair_shape.finer(W, T, UV, np.stack([comp, own], 1), c.get('fine', 0.0008), ridges=c.get('ridges', False))
    comp, own = tag.T
    W = hair_shape.rounded(project.split(name)[0], W, T, c['round'], own) if 'round' in c else W
    W = tailor.pull(W, c.get('pull', []))  # single locks that hang in the wrong place
    W = hair_shape.lay(W, T, c.get('lay', []))
    W, sunk = (
        hair_shape.clear(
            project.split(name)[0], W, T, f['clear'], f.get('over_ears'), f.get('hug', ((0, 1),)), f.get('hug_front'), f.get('neck', 0)
        )
        if 'clear' in f
        else (W, np.zeros(len(T), bool))
    )
    W = tailor.pull(W, c.get('tuck', []))  # ends that lie on the ear go under it
    W = soft.relax(W, T, c.get('relax', []))
    W, over = hair_shape.drape(project.split(name)[0], W, T, c['drape']) if 'drape' in c else (W, np.zeros(len(W), int))
    return W, T, UV, comp, own, sunk, over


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


def even(k, T, n, rounds):
    """A yes or no per triangle as a smooth value per point, so that the border between the two does not follow the triangles."""
    a = np.zeros(n)
    for v in [k.astype(float)] + [None] * rounds:
        v = a[T].mean(1) if v is None else v
        a = np.bincount(T.ravel(), np.repeat(v, 3), n) / np.maximum(np.bincount(T.ravel(), minlength=n), 1)
    return a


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
    inn = inside(W, T, MID) & (made is None or made['part'][T[:, 0]] == 0)
    inn = (even(inn, T, len(V), d['even'])[T[ti]] * w[..., 0]).sum(1) > 0.5 if 'even' in d else inn[ti]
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
    q[on] = 1 + np.digitize(L, d.get('tell', [45, 66]))
    few = np.zeros(on.shape, bool)
    for v in (1, 2, 3):
        _, l, a, _ = cv2.connectedComponentsWithStats((q == v).astype(np.uint8))
        few |= (a[l, 4] < d.get('specks', 150)) & (q == v)
    Q = np.zeros(on.shape)
    Q[on] = L
    L = np.where(few, nearest_fill(on & ~few, [Q])[0], Q)[on]  # specks take the tone round them
    if 'rounded' in d:
        L = hair_drawing.rounded(L, inn, pos, nrm, d['rounded'])
    for a, (lo, hi) in zip(d.get('steps', [31, 52, 66.5]), (('line', 'shade'), ('shade', 'base'), ('base', 'light'))):
        col = col + (C[hi] - C[lo]) * S((L - a) / 5 + 0.5)[:, None]
    col[inn] = C['shade']
    return col


def flow(d, a, b):
    """Hair that runs over the head from the direction a to the direction b, for unit vectors d: how far along each lies (0 to 1), the angle round that way, and how wide one unit of the angle is on a ball of radius 1."""
    o = unit(np.array([[0, -0.75, 0.66]]))[0]  # seen from below the chin, where no hair grows
    x = np.array([1.0, 0, 0])
    y = np.cross(o, x)
    flat = lambda v: ((v @ x) + 1j * (v @ y)) / np.maximum(1 - v @ o, 1e-4)
    z, f, t = flat(d), flat(unit(np.array([a], float)))[0], flat(unit(np.array([b], float)))[0]
    w = (z - f) / (z - t + 1e-9)
    w = w / np.exp(np.median(np.log(np.abs(w) + 1e-9)))
    u = np.arctan(np.abs(w)) * 2 / np.pi
    return u, np.angle(w), np.sin(u * np.pi)


def combed(C, q, pos, nrm, kind, part, al, ro, across):
    """Hair drawn as one combed mass. On the skull the strands run from "from" to "to", in a free lock along it, but the parts in "along" go on from the head, where u grows by "down" per metre. "strands" and "hang" say how many shades, lines and sheens there are, see strands() in hair_flows, and "by_part" the same for the locks of one part. "rim" is how strong the shade and the line along the edges of a lock are. With "ink" the locks are drawn by inked()."""
    rim = q.get('rim', [0.7, 1])
    d = pos - hair_shape.middle(MID[1] + 0.105, pos[:, 1])
    u, a, r = flow(unit(d), q['from'], q['to'])
    u = u + np.maximum(MID[1] - pos[:, 1], 0) * q.get('down', 0)
    sh, ln, hi = hair_flows.strands(q['strands'], a, u, r * 0.12 + 0.002)
    if 'ink' in q:  # free locks like those of a portrait, and the hair on the skull dark as roots
        h = kind == HANG
        col = C['root'] * (1 - sh[:, None]) + C['deep'] * sh[:, None]
        col = col * (1 - ln[:, None]) + C['line'] * ln[:, None]
        i = np.floor(al[h] + 1e-6)
        n = np.searchsorted(np.unique(part[h]), part[h]) * 100 + i
        half = np.abs(across[h]) / np.maximum(np.abs(ro[h]), 0.05)
        for k in np.unique(n):
            half[n == k] = np.median(half[n == k])
        col[h] = inked(C, q['ink'], n, al[h] - i, ro[h], half, (unit(d[h]) * nrm[h]).sum(1))
        return col
    h = (kind == HANG) & ~np.isin(part, q.get('along', []))
    for p in np.unique(part[h]):
        m = h & (part == p)
        i = np.floor(al[m] + 1e-6)
        sh[m], ln[m], hi[m] = hair_flows.strands(
            q.get('by_part', {}).get(str(p), q['hang']), i * 2.399 + across[m] / 0.05, al[m] - i, np.full(m.sum(), 0.05)
        )
    k = kind >= LOCK
    k &= kind != CAP
    t = al - np.floor(al + 1e-6)
    k = k * S((t - np.where(np.isin(part, q.get('along', [])), 0.55, 0.12)) / 0.1)
    edge = S((np.abs(ro) - 0.84) / 0.05 + 0.5) * k
    sh = np.maximum.reduce(
        [
            sh,
            edge * rim[0],
            S((-nrm[:, 1] - 0.55) / 0.10) * ~h,
            S((-(unit(d) * nrm).sum(1) + 0.05) / 0.1) * ~np.isin(part, [int(p) for p in q.get('by_part', {})]),
        ]
    )
    hi = hi * (1 - sh)
    col = np.repeat(C['base'][None], len(pos), 0)
    for m, c in ((hi, 'light'), (sh, 'shade'), (np.maximum(ln, S((np.abs(ro) - 0.93) / 0.03 + 0.5) * k * rim[1]), 'line')):
        col = col * (1 - m[:, None]) + C[c] * m[:, None]
    return col


def inked(C, q, i, t, ro, half, out, px=0.0003):
    """Locks drawn strand by strand, as in a portrait. Per texel: the number i of its lock, t along it, ro across it (-1 to 1), half its width in metres, and how far it looks away from the head. Every lock gets a dark contour with a pale strand beside it on one side and shade on the other, long strands of shade, light and ink that end in points, a broken sheen and a dark root. "sheen" [[where, half length, share of the strands], …] and "root", its length, are lists with one entry per part that has locks. Strands lie "every" so many metres. "cover" [number of the first and last lock, until where] shades what lies under other locks."""
    mix = lambda a, b, k: C[a] * (1 - k) + C[b] * k
    tone = dict(
        deep=C['deep'],
        shade=C['shade'],
        line=C['line'],
        light=C['light'],
        pale=mix('base', 'light', 0.55),
        dusk=mix('base', 'shade', 0.5),
        glow=C['glow'],
    )
    col = np.repeat(C['base'][None], len(t), 0)
    for k in np.unique(i):
        m = np.nonzero(i == k)[0]
        rng = np.random.RandomState(q.get('seed', 1) * 1000 + int(k))
        u, s, h = t[m], ro[m], half[m][0]
        c = col[m]
        n = max(2, int(round(2 * h / q.get('every', 0.0042))))

        def put(name, a):
            nonlocal c
            c = c * (1 - a[:, None]) + tone[name] * a[:, None]

        def wedge(at, a, b, w, bend=0.0):
            v = np.clip((u - a) / (b - a), 0, 1)
            f = np.sin(np.pi * v**0.7) ** 0.8
            return S((w * f - np.abs(s - at - bend * (v - 0.5)) * h) / px + 0.5) * (v > 0) * (v < 1)

        spot = lambda: (np.arange(n) + rng.uniform(0.15, 0.85, n)) / n * 1.8 - 0.9
        side = 1 if rng.rand() < 0.5 else -1
        for at in spot()[rng.rand(n) < 0.6]:
            a = rng.uniform(0.02, 0.5)
            put('pale', wedge(at, a, a + rng.uniform(0.3, 0.55), rng.uniform(0.0008, 0.0022), rng.uniform(-0.1, 0.1)))
        for name, share, lo, hi in (('dusk', 0.8, 0.0014, 0.0034), ('shade', 0.9, 0.001, 0.0027)):
            for at in spot()[rng.rand(n) < share]:
                a, b = (
                    (rng.uniform(-0.05, 0.1), rng.uniform(0.3, 0.75))
                    if rng.rand() < 0.5
                    else (rng.uniform(0.35, 0.65), rng.uniform(0.92, 1.1))
                )
                put(name, wedge(at, a, b, rng.uniform(lo, hi), rng.uniform(-0.12, 0.12)))
        put('shade', S((s * side - 1 + (0.0042 * np.sin(np.pi * np.clip(u, 0, 1) ** 0.8) + 0.0006) / h) * h / px + 0.5))
        x = (s + 1) / 2 * n * 1.35
        j = np.floor(x).astype(int)
        z = 1 - np.abs(x % 1 * 2 - 1)  # 1 in the middle of a strand, 0 between two
        r = rng.rand(4, j.max() + 2)
        for where, long, share in q['sheen'][int(k) // 100]:
            g = long * (0.35 + 0.65 * r[1][j]) * z**0.7
            v = np.abs(u - where - 0.35 * long * (r[2][j] - 0.5))
            on = (np.roll(r[0], int(where * 50))[j] < share) & (np.abs(s) < 0.9)
            put('light', S((g * 1.25 - v) / 0.004 + 0.5) * on)
            put('glow', S((g * 0.75 - v) / 0.004 + 0.5) * on * (z > 0.25))
        for at in spot()[rng.rand(n) < 0.6]:
            a = rng.uniform(0.0, 0.35)
            put('line', wedge(at, a, a + rng.uniform(0.35, 0.65), rng.uniform(0.0004, 0.0009), rng.uniform(-0.1, 0.1)))
        rim = lambda d, w: S((w - np.abs((1 - np.abs(s)) * h - d)) / px + 0.5)
        put('light', rim(0.0027, 0.0007) * (s * side < 0) * S((u - 0.06) / 0.03) * S((0.9 - u) / 0.05))
        put('line', S((0.0015 - (1 - np.abs(s)) * h) / px + 0.5))
        root = q['root'][int(k) // 100] + 1e-6
        put('shade', S((root * (1 + 1.4 * z * r[3][j]) - u) / 0.006 + 0.5))
        put('deep', S((root * 0.45 * (1 + 1.6 * z * r[1][j]) - u) / 0.006 + 0.5))
        for lo, hi, until in q.get('cover', []):
            if lo <= k <= hi:
                put('shade', S((until * (1 + 0.16 * (z * r[2][j] - 0.5)) - u) / 0.008 + 0.5) * 0.9)
                put('deep', S((until * 0.9 * (1 + 0.2 * (z * r[0][j] - 0.5)) - u) / 0.008 + 0.5) * 0.55)
        a = S((0.05 - out[m]) / 0.1)
        c = c * (1 - a[:, None]) + (c * 0.25 + tone['deep'] * 0.75) * a[:, None]  # the side that looks at the head
        col[m] = c
    return col


def toned(col, pos, tones):
    """Lighter or darker places, such as grey temples: a soft ellipsoid round "at" with the half widths "size" in metres, on both sides, and how much "light" changes there."""
    lab = cv2.cvtColor(np.float32(col[None] / 255), cv2.COLOR_RGB2LAB)[0]
    for q in tones:
        d = (np.c_[np.abs(pos[:, 0]), pos[:, 1:]] - q['at']) / q['size']
        lab[:, 0] += q['light'] * np.exp(-0.5 * (d * d).sum(1))
    return cv2.cvtColor(np.clip(lab, [0, -127, -127], [100, 127, 127]).astype(np.float32)[None], cv2.COLOR_LAB2RGB)[0] * 255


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
    V, T, UV = b.V, b.T, b.UV
    for q, folds in c.get('open', []):
        V, k = hair_shape.opened(V, T, q)
        T, UV = T[k], UV[k]
        V = soft.relax(V, T, folds)
    if 'braid' in c:
        UV = UV * [1 - c['braid']['strip'], 1]
    C = {**tones(c['color']), **{k: np.array([int(v[i : i + 2], 16) for i in (1, 3, 5)], float) for k, v in c.get('shades', {}).items()}}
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
        if 'combed' in c:
            g = lambda a: (made[a][T[ti]] * w[..., 0]).sum(1)
            kind, part = (made[a][T[ti][:, 0]] for a in ('kind', 'part'))
            col = combed(C, c['combed'], (W[T[ti]] * w).sum(1), nrm, kind, part, g('along'), g('round'), g('across'))
        elif made is not None:
            col = made_parts(C, col, W, T, nrm, ti, w, made)
        if 'tones' in c:
            col = toned(col, (W[T[ti]] * w).sum(1), c['tones'])
        img = np.zeros((N, N, 3))
        img[on] = col
    W, T, UV, at, own, sunk, over = settle(name, W, T, UV, c, comp, loose(c, V, comp, made))
    drop = np.isin(at, [k for k in np.unique(comp) if np.ptp(V[comp == k], 0).max() < c.get('drop_pieces', 0)])[T].any(1)
    X = np.c_[np.abs(W[:, 0]), W[:, 1:]]
    for lo, hi in c.get('cut', []):
        drop |= ((X[T] > lo) & (X[T] < hi)).all((1, 2))  # boxes in metres, for both sides
    poke = hair_shape.poking(W, T, MID) if 'round' in c else 0 * sunk
    print('inner side through the outer: %d triangles' % poke.sum())
    drop |= sunk | (poke > 0)
    T, UV = T[~drop], UV[~drop]
    own = (own[T] > 0).any(1)
    if 'braid' in c:
        P, I, Q = hair_shape.braid(W, T, c['braid'])
        T, UV, own = np.r_[T, I + len(W)], np.r_[UV, Q], np.r_[own, np.zeros(len(I), bool)]
        W, over = np.r_[W, P], np.r_[over, np.zeros(len(P), int)]
        if sys.argv[2:] != ['place']:
            on = raster(np.stack([UV[..., 0] * N, (1 - UV[..., 1]) * N], -1), (N, N))[0] >= 0
    if sys.argv[2:] != ['place']:
        if 'ink' in c:
            if 'free' in c['ink']:  # thin locks get a line of their own
                k = hair_shape.strands(W, T, *c['ink']['free'])
                print('free locks: %d' % k.max())
                over = np.where((over == 0) & (k > 0), k + over.max(), over)
            img[on] = hair_ink.draw(on, W, T, UV, C, c['ink'], over)
        (img,) = nearest_fill(on, [img])
        cv2.imwrite(f'{os.environ.get("LOOK", "work/look")}/{name}.png', np.clip(img, 0, 255)[..., ::-1].astype(np.uint8))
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
    if 'plain_light' in c:  # the light falls on the hair as on one smooth shape, by this share
        o = unit(W - hair_shape.middle(MID[1] + 0.105, W[:, 1]))[T]
        k = ((No * o).sum(2, keepdims=True) > 0) * c['plain_light']
        if 'ink' in c:  # the inner side too, or every small fold behind the neck shows as a patch
            inner = ((No * o).sum(2, keepdims=True) < -0.2) * 0.9
            if isinstance(c['ink'], list):
                k = k - inner
            else:  # free locks count as outside all round, or triangles at their rim get teeth of light
                k = np.where((over[T] > 0).all(1)[:, None, None], c['plain_light'], k - inner)
        No = No * (1 - np.abs(k)) + o * k
        No = No / (np.linalg.norm(No, axis=2, keepdims=True) + 1e-9)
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
