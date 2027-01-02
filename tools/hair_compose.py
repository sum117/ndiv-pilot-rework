"""Builds the mesh of a wig that has no Tripo mesh, from the "parts" in its file: pieces of other wigs, tufts, bands and braids. hair_compose.py female_hair_braid
All numbers are in the frame of the wig's drawings: 1.0 high, front towards +Z. Only "cap", "swept", "hang" and "bun", which follow the body, are in metres of it."""

import sys, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy.interpolate import PchipInterpolator, CubicSpline
from tools import project, hair_shape
from tools.overlay import tris

DRAWN, TIE, STRAND, LOCK, CAP, HANG = range(6)  # how paint_hair colours a part
unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)


def used(V, F):
    u, i = np.unique(np.concatenate([f for f in F]), return_inverse=True)
    k = np.cumsum([0] + [len(f) for f in F])
    return V[u], [i[a:b] for a, b in zip(k, k[1:])]


def taken(q, body):
    """A piece of another wig: only its loose parts inside "box", only what lies behind the plane "cut" [point, direction], the hole closed with a dome."""
    d = np.load(f'{project.ROOT}/work/mesh/{q.get("body", body)}_hair_{q["from"]}.npz')
    V = d['V']
    F = [f[f >= 0] for f in d['F']]
    from tools.paint_hair import pieces

    comp = pieces(V, tris(d['F']))
    size = {k: np.ptp(V[comp == k], 0).max() for k in np.unique(comp)}
    ok = np.array([size[k] > q.get('least', 0.1) for k in comp])
    if 'box' in q:
        lo, hi = np.array(q['box'])
        ok &= np.isin(comp, [k for k in size if (V[comp == k] > lo).all() and (V[comp == k] < hi).all()])
    F = [f for f in F if ok[f[0]]]
    if 'cut' in q:
        for at, n in q['cut']:
            n = unit(np.array(n, float))
            h = (V - at) @ n
            F = [f for f in F if (h[f] < 0).all()]
            E = {}
            for f in F:
                for a, b in zip(f, np.roll(f, -1)):
                    E[(a, b)] = 1
            nxt = {b: a for a, b in E if (b, a) not in E}
            loops = []
            while nxt:
                l = [next(iter(nxt))]
                while l[-1] in nxt:
                    l.append(nxt.pop(l[-1]))
                loops.append(l[:-1])
            near = [l for l in loops if len(l) > 5 and np.abs(h[l]).max() < q.get('near', 0.12)]
            for l in near:
                # the dome: rings from the rim to its middle, lifted along the cut's direction
                P = V[l]
                c = P.mean(0)
                r = np.linalg.norm(P - c, axis=1).mean()
                prev = np.array(l)
                for t in (0.7, 0.4):
                    ring = c + (P - c) * t + n * r * q.get('dome', 0.35) * (1 - t * t)
                    i = np.arange(len(l)) + len(V)
                    V = np.r_[V, ring]
                    F += [np.array([a, b, d_, c_]) for a, b, d_, c_ in zip(prev, np.roll(prev, -1), np.roll(i, -1), i)]
                    prev = i
                    h = np.r_[h, np.full(len(l), -1.0)]
                V = np.r_[V, [c + n * r * q.get('dome', 0.35)]]
                h = np.r_[h, -1.0]
                F += [np.array([a, b, len(V) - 1]) for a, b in zip(prev, np.roll(prev, -1))]
            # rim and dome settle into the cap
            E = np.unique(np.sort(np.concatenate([np.stack([f, np.roll(f, -1)], 1) for f in F]), 1), axis=0)
            m = np.zeros(len(V), bool)
            m[np.concatenate(near + [[]]).astype(int)] = 1
            for _ in range(2):
                m[E[m[E].any(1)].ravel()] = 1
            m[len(d['V']) :] = 1
            deg = np.maximum(np.bincount(E.ravel(), minlength=len(V)), 1)
            for _ in range(q.get('settle', 12)):
                A = np.zeros_like(V)
                np.add.at(A, E[:, 0], V[E[:, 1]])
                np.add.at(A, E[:, 1], V[E[:, 0]])
                V = np.where(m[:, None], 0.5 * V + 0.5 * A / deg[:, None], V)
    return used(V, F)


def frame(C):
    t = unit(np.gradient(C, axis=0))
    x = unit(np.cross([0, 0, -1.0], t))
    return t, x, np.cross(t, x)


def tube(C, rx, ry, sides, X=None):
    """A closed tube along the points C with half widths rx (sideways) and ry (depth)."""
    t, x, y = frame(C)
    a = np.arange(sides) * 2 * np.pi / sides
    V = (C[:, None] + x[:, None] * (rx[:, None] * np.cos(a))[..., None] + y[:, None] * (ry[:, None] * np.sin(a))[..., None]).reshape(-1, 3)
    n = len(C)
    F = [
        np.array([i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j])[::-1]
        for i in range(n - 1)
        for j in range(sides)
    ]
    return V, F + [np.arange(sides), np.arange(sides)[::-1] + (n - 1) * sides]


def path(P, n, bent=0):
    """n points along the smooth line through P and how far along each lies, 0 to 1. bent is the share of the points that gathers where the line bends."""
    P = np.array(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    C = CubicSpline(s / s[-1], P)
    t = np.linspace(0, 1, n)
    if bent:
        k = np.linspace(0, 1, 400)
        d = np.diff(C(k), axis=0)
        turn = np.arccos(np.clip((unit(d[1:]) * unit(d[:-1])).sum(1), -1, 1))
        w = (1 - bent) / 399 + bent * np.interp(np.arange(399) + 0.5, np.arange(1, 399), turn) / turn.sum()
        t = np.interp(t, np.r_[0, np.cumsum(w) / w.sum()], k)
    return C(t), t


def tuft(q):
    """A tail of pointed locks round one path. Each lock: [sideways, depth, share of the length, width, depth of the lock, turn outwards at the tip]."""
    n = q.get('rings', 9)
    C = path(q['path'], 40)[0]
    out = []
    for sx, sz, l, w, h, o in q['locks']:
        k = np.linspace(0, l, n) ** 1.0
        c = np.stack([np.interp(k, np.linspace(0, 1, 40), C[:, i]) for i in range(3)], 1)
        g = PchipInterpolator(*np.array(q.get('grow', [[0, 0.55], [0.25, 1], [0.6, 1], [1, 0.85]])).T)(k / l)
        c[:, 0] += sx * g + o * (k / l) ** 3
        c[:, 2] += sz * g
        p = PchipInterpolator(*np.array(q.get('taper', [[0, 0.5], [0.2, 0.9], [0.5, 1], [0.8, 0.62], [1, 0.03]])).T)(k / l)
        out.append(tube(c, w * p, h * p, q.get('sides', 6)))
    return join(out)


def band(q):
    C = np.array(q['at'], float) + unit(np.array(q['axis'], float)) * np.array([-1, -0.6, 0.6, 1])[:, None] * q['half']
    r = np.array([0.86, 1, 1, 0.86]) * q['radius']
    return tube(C, r, r * q.get('flat', 1), 12)


def braid(q):
    """Three strands that cross each other, each a flat tube. "turns" is the number of bulges on one side. Also returns how far along its weave each point lies (0 to .5 of every 1 is in front) and where across the strand."""
    n = q['rings']
    C = path(q['path'], n)[0]
    s = np.linspace(0, 1, n)
    t, x, y = frame(C)
    W, D = [np.interp(s, np.linspace(0, 1, len(q[k])), q[k]) for k in ('wide', 'thick')]
    out = []
    al = []
    ro = []
    for k in range(3):
        f = 2 * np.pi * (q['turns'] / 3 * s + k / 3)
        c = C + x * (W * 0.52 * np.sin(f))[:, None] + y * (D * 0.5 * np.sin(2 * f))[:, None]
        a = np.arange(8) * 2 * np.pi / 8
        tt = unit(np.gradient(c, axis=0))
        xx = unit(np.cross(y, tt))
        yy = np.cross(tt, xx)
        out.append(
            (
                (
                    c[:, None]
                    + xx[:, None] * (W[:, None] * 0.56 * np.cos(a))[..., None]
                    + yy[:, None] * (D[:, None] * 0.62 * np.sin(a))[..., None]
                ).reshape(-1, 3),
                tube(c, W, D, 8)[1],
            )
        )
        al.append(np.repeat(f / np.pi, 8))
        ro.append(np.tile(np.cos(a), n))
    V, F = join(out)
    return V, F, np.r_[tuple(al)], np.r_[tuple(ro)]


def cap(q, body):
    """Short hair on the skull: a sheet from the hairline [[angle round the head, y], …] up to the crown, thick at the top and thin at its edge, which has teeth. "crowd" up to .7 puts more of the columns in front, for a fine hairline. "full" makes it fuller in some directions: [[direction, half width in degrees, metres], …], "part" [depth, half width] presses a parting into its front."""
    n, m = q.get('columns', 56), q.get('rows', 9)
    top = hair_shape.head(body)[0]
    a = np.linspace(-1, 1, n, endpoint=False)
    a = 180 * (a + q.get('crowd', 0) * (a**3 - a))
    y = np.interp(np.abs(a), *np.array(q['hairline'], float).T)
    y -= (
        q.get('teeth', 0)
        * np.interp(np.abs(a), *np.array(q.get('teeth_by', [[0, 1]]), float).T)
        * (np.array([0, 1, 0.3])[np.arange(n) % 3] * np.random.RandomState(3).uniform(0.4, 1.3, n) if q.get('ragged') else np.arange(n) % 2)
    )
    t = np.linspace(0, 1, m)
    r = np.radians(a)
    V = np.stack(
        [
            np.stack([0.10 * np.sin(r) * np.cos(u * 1.5), y + (top - y) * np.sin(u * 1.5), 0.12 * np.cos(r) * np.cos(u * 1.5) - 0.014], -1)
            for u in t
        ]
    ).reshape(-1, 3)
    lift = np.repeat(q['thick'] * np.minimum(1, 0.3 + t * 2), n)
    d = unit(V - hair_shape.middle(top, V[:, 1]))
    for at, wide, by in q.get('full', []):
        e = np.clip(np.repeat(t, n) / q.get('rise', 0.35), 0, 1)
        lift += by * np.exp(-0.5 * (np.degrees(np.arccos(np.clip(d @ unit(np.array(at, float)), -1, 1))) / wide) ** 2) * e * (2 - e)
    if 'part' in q:
        lift -= (
            q['part'][0]
            * np.exp(-((V[:, 0] / q['part'][1]) ** 2))
            * np.clip((V[:, 2] + 0.02) / 0.03, 0, 1)
            * np.clip(np.repeat(t, n) / 0.2, 0, 1)
        )
    V, _ = hair_shape.onto(body, V, lift)
    V = np.r_[V, V[-n:].mean(0)[None]]
    return (
        V,
        [np.array([i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j]) for i in range(m - 1) for j in range(n)]
        + [np.array([(m - 1) * n + j, (m - 1) * n + (j + 1) % n, m * n]) for j in range(n)],
        np.r_[np.repeat(t, n), 1.0],
        np.r_[np.tile(np.abs(a) / 180, m), 0.0],
    )


def swept(q, body):
    """Pointed locks combed over the skull. Each: "path" of points, of which only the direction from the middle of the head counts, "lift" above the skin along it, and half its width."""
    out = []
    al = []
    ro = []
    n, m = q.get('rings', 10), q.get('sides', 6)
    t = np.linspace(0, 1, n)
    a = np.arange(m) * 2 * np.pi / m
    f = lambda k, d: PchipInterpolator(*np.array(q.get(k, d)).T)(t)
    for i, l in enumerate(q['locks']):
        for s in (1, -1) if l.get('both') else (1,):
            c, up = hair_shape.onto(body, path(l['path'], n)[0] * [s, 1, 1], np.interp(t, np.linspace(0, 1, len(l['lift'])), l['lift']))
            d = unit(np.gradient(c, axis=0))
            x = unit(np.cross(up, d))
            w = l['wide'] * f('taper', [[0, 0.55], [0.2, 1], [0.6, 0.95], [0.85, 0.5], [1, 0.04]])
            h = l.get('thick', q.get('thick', 0.007)) * f('body', [[0, 0.5], [0.3, 1], [0.8, 0.8], [1, 0.1]])
            out.append(
                (
                    (
                        c[:, None]
                        + x[:, None] * (w[:, None] * np.cos(a))[..., None]
                        + np.cross(d, x)[:, None] * (h[:, None] * np.sin(a))[..., None]
                    ).reshape(-1, 3),
                    tube(c, w, h, m)[1],
                )
            )
            al.append(len(al) + np.repeat(t, m) * 0.998)
            ro.append(np.tile(np.cos(a), n))
    V, F = join(out)
    return V, F, np.concatenate(al), np.concatenate(ro)


def hang(q, body):
    """Locks that hang free, each flat and pointed with its broad side away from the neck: "path" in metres, of which the first points may follow the skull with "lift", half width "wide", "both" for the other side too. "bend" 1 curves each lock round the head and neck like the hair beside it, 0 leaves it flat, and "smooth" rounds take kinks out of the paths. "bent" is the share of the rings that gathers where a lock bends. With "strips" each lock gets a straight strip of the texture, see strips(), and its strands draw together towards the tip. Also returns how far across its lock each point lies, in metres."""
    out = []
    al = []
    ro = []
    ac = []
    n, m = q.get('rings', 14), q.get('sides', 6)
    a = np.arange(m) * 2 * np.pi / m
    f = lambda k, d: PchipInterpolator(*np.array(k or q.get(d[0], d[1]), float).T)(t)
    for l in q['locks']:
        for s in (1, -1) if l.get('both') else (1,):
            c = np.array(l['path'], float)
            if 'lift' in l:  # the first points lie so high above the skull
                k = len(l['lift'])
                c[:k] = hair_shape.onto(body, c[:k], np.array(l['lift'], float))[0]
            c, t = path(c, n, q.get('bent', 0))
            c = c * [s, 1, 1]
            for _ in range(q.get('smooth', 0)):
                c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
            d = unit(np.gradient(c, axis=0))
            up = c - hair_shape.middle(hair_shape.head(body)[0], c[:, 1])
            x = unit(np.cross(unit(up), d))
            w = l['wide'] * f(l.get('taper'), ('taper', [[0, 0.5], [0.15, 0.9], [0.45, 1], [0.75, 0.75], [1, 0.03]]))
            h = l.get('thick', q.get('thick', 0.007)) * f(None, ('body', [[0, 0.5], [0.3, 1], [0.8, 0.7], [1, 0.1]]))
            e = w[:, None] * np.cos(a)
            e = -l.get('bend', q.get('bend', 0)) * e * e / (2 * np.maximum(np.linalg.norm(up, axis=1), 0.05))[:, None]
            out.append(
                (
                    (
                        c[:, None]
                        + x[:, None] * (w[:, None] * np.cos(a))[..., None]
                        + np.cross(d, x)[:, None] * (h[:, None] * np.sin(a) + e)[..., None]
                    ).reshape(-1, 3),
                    tube(c, w, h, m)[1],
                )
            )
            al.append(len(al) + np.repeat(t, m) * 0.998)
            ro.append(np.tile(np.cos(a), n))
            ac.append(((l['wide'] + 0 * w if q.get('strips') else w)[:, None] * np.cos(a)).ravel())
    V, F = join(out)
    return V, F, np.concatenate(al), np.concatenate(ro), np.concatenate(ac)


LOW = 0.27  # the share of the texture, from below, that is left for everything but strips


def strips(locks, rows=4, N=2048, gap=5, behind=0.25):
    """Texture coordinates for locks: straight strips side by side, root below, so that strands run along the texels. locks: one (half width in metres, sides, faces as corner numbers inside the lock) each. The half of a lock that looks at the head gets the share behind of the width. One array per lock, with a row per corner."""
    wide = np.array([2 * l[0] * (1 + behind) for l in locks])
    order = np.argsort(-wide)

    def rows_for(k):
        at, row, x = {}, 0, 0.0
        for i in order:
            p = wide[i] * k + gap
            if x + p > N:
                row, x = row + 1, 0.0
            at[i] = (row, x)
            x += p
        return at, row + 1

    lo, hi = 100.0, 40000.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rows_for(mid)[1] <= rows else (lo, mid)
    at = rows_for(lo)[0]
    print('strips: %d locks, %.2f mm a texel' % (len(locks), 1000 / lo))
    high = (1 - LOW) / rows
    out = []
    for i, (w, m, n, F) in enumerate(locks):
        row, x = at[i]
        k = np.linspace(0, 1, m // 2 + 1)
        u = np.r_[k / (1 + behind), (1 + behind * k[1:]) / (1 + behind)]  # round the lock: first its outside, then its inside
        uv = []
        for f in F:
            r, j = f // m, f % m
            j = np.where((j == 0) & (j.max() == m - 1) & (len(f) == 4), m, j)
            uv.append(
                np.stack(
                    [(x + gap / 2 + u[j] * wide[i] * lo) / N, LOW + (row + (gap / 2 + r / (n - 1) * (high * N - gap)) / (high * N)) * high],
                    1,
                )
            )
        out.append(np.concatenate(uv))
    return out


def bun(q, body):
    """A twisted knot of hair: locks that start under its rim and wind over a flattened ball to the dimple in its middle. "at" is its middle and "axis" the way it looks, in metres of the body, "radius" [across, upwards, along the axis], "turns" how far a lock winds on its way. Returns the same as hang()."""
    n, m, k = q.get('rings', 15), q.get('sides', 6), q['locks']
    z = unit(np.array(q['axis'], float))
    x = unit(np.cross([0, 1.0, 0], z))
    M = np.stack([x, np.cross(z, x), z])
    R = np.array(q['radius'], float)
    t = np.linspace(0, 1, n)
    a = np.arange(m) * 2 * np.pi / m
    th = np.radians(np.interp(t, [0, 1], q.get('over', [128, 7])))
    dent = 1 - q.get('dimple', 0.3) * np.exp(-((np.degrees(th) / 24) ** 2))
    out, al, ro, ac = [], [], [], []
    for i in range(k):
        big = 1 + q.get('uneven', 0.0) * np.sin(i * 2.4)
        ph = 2 * np.pi * (i / k + q['turns'] * t**0.85)
        d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
        c = d * R * (dent * (1 + 0.05 * (big - 1)))[:, None]
        up = unit(d / R)
        g = unit(np.gradient(c, axis=0))
        s = unit(np.cross(up, g))
        # a lock is as wide as its share of the ring, seen across its own slanted way
        ring = 2 * np.pi * np.linalg.norm(c[:, :2], axis=1) / k
        e = np.stack([-np.sin(ph), np.cos(ph), 0 * ph], 1)
        w = np.maximum(ring * np.abs((s * e).sum(1)) * 0.5 * q.get('overlap', 1.35), 0.0016) * big
        h = q['thick'] * np.interp(t, [0, 0.12, 0.75, 1], [0.4, 1, 0.8, 0.35])
        P = c[:, None] + s[:, None] * (w[:, None] * np.cos(a))[..., None] + np.cross(g, s)[:, None] * (h[:, None] * np.sin(a))[..., None]
        out.append((P.reshape(-1, 3) @ M + q['at'], tube(c, w, h, m)[1]))
        al.append(i + np.repeat(t, m) * 0.998)
        ro.append(np.tile(np.cos(a), n))
        ac.append((w[:, None] * np.cos(a)).ravel())
    V, F = join(out)
    return V, F, np.concatenate(al), np.concatenate(ro), np.concatenate(ac)


def outward(V, F):
    """Faces turned so that they look out of the closed shape."""
    return (
        (V, F)
        if sum(np.dot(V[f[0]], np.cross(V[f[i]], V[f[i + 1]])) for f in F for i in range(1, len(f) - 1)) > 0
        else (V, [f[::-1] for f in F])
    )


def join(P):
    k = np.cumsum([0] + [len(v) for v, _ in P])
    return np.concatenate([v for v, _ in P]), [f + a for (_, F), a in zip(P, k) for f in F]


def build(name):
    body = project.split(name)[0]
    fit = project.hair(name)['fit']
    out = []
    att = []
    own = []  # the locks that get a strip, as (half width, sides, rings, faces), or the corners of a part without
    for i, q in enumerate(project.hair(name)['parts']):
        a = None
        V, F, *a = (
            taken(q, body)
            if 'from' in q
            else tuft(q['tuft'])
            if 'tuft' in q
            else band(q['band'])
            if 'band' in q
            else cap(q['cap'], body)
            if 'cap' in q
            else swept(q['swept'], body)
            if 'swept' in q
            else hang(q['hang'], body)
            if 'hang' in q
            else bun(q['bun'], body)
            if 'bun' in q
            else braid(q['braid'])
        )
        V, F = (V, F) if 'from' in q else outward(V, F)
        V = (
            (V - fit['move']) @ np.linalg.inv(hair_shape.turn(fit)) + [0, fit['pivot_y'], 0]
            if {'cap', 'swept', 'hang', 'bun'} & set(q)
            else V
        )
        V = V - q.get('pivot', [0, 0, 0])
        c, s = np.cos(np.radians(q.get('turn', 0))), np.sin(np.radians(q.get('turn', 0)))
        V = V @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) * q.get('scale', 1.0) + q.get('move', [0, 0, 0])
        for g in q.get(
            'gather', []
        ):  # draws the lower end behind her together towards one point per side; the middle stays and is lifted by arch
            p = np.array(g['to'], float) * np.where(V[:, :1] >= 0, 1, -1) ** np.array([1, 0, 0])
            t = np.clip((g['from'] - V[:, 1]) / (g['from'] - g['to'][1]), 0, 1) * np.clip((g['z'] - V[:, 2]) / 0.08, 0, 1)
            t = t * t * (3 - 2 * t)
            x = np.clip(np.abs(V[:, 0]) / g['to'][0], 0, 1)
            V[:, 1] += g.get('arch', 0) * t * np.cos(np.pi / 2 * x) ** 2
            u = np.clip(x / 0.6, 0, 1)
            V[:, 2] += (p - V)[:, 2] * g['share'] * t
            V[:, 0] += (p - V)[:, 0] * g['share'] * t * u * u * (3 - 2 * u)
        for m in (1, -1) if q.get('mirror') else (1,):
            out.append((V * [m, 1, 1], [f[::m] for f in F]))
            if q.get('hang', {}).get('strips'):
                h = q['hang']
                n, k = h.get('rings', 14), h.get('sides', 6)
                wide = [l['wide'] for l in h['locks'] for _ in range(2 if l.get('both') else 1)]
                per = len(F) // len(wide)
                own += [(w, k, n, [f - j * n * k for f in out[-1][1][j * per : (j + 1) * per]]) for j, w in enumerate(wide)]
            else:
                own.append(sum(map(len, F)))
            att.append(
                (
                    np.full(len(V), i),
                    np.full(
                        len(V),
                        TIE
                        if 'band' in q or q.get('tie')
                        else STRAND
                        if 'braid' in q
                        else LOCK
                        if 'swept' in q
                        else HANG
                        if 'hang' in q or 'bun' in q
                        else CAP
                        if 'cap' in q
                        else DRAWN,
                    ),
                    a[0] if a else np.zeros(len(V)),
                    a[1] if a else np.zeros(len(V)),
                    a[2] if len(a) > 2 else np.zeros(len(V)),
                )
            )
    V, F = join(out)
    L = max(len(f) for f in F)
    P = np.full((len(F), L), -1, int)
    for i, f in enumerate(F):
        P[i, : len(f)] = f
    p, k, al, ro, ac = [np.concatenate(a) for a in zip(*att)]
    locks = [l for l in own if isinstance(l, tuple)]
    more = {}
    if locks:
        uv = iter(strips(locks))
        more['uv'] = np.concatenate([next(uv) if isinstance(l, tuple) else np.full((l, 2), np.nan) for l in own])
    np.savez(f'{project.ROOT}/work/mesh/{name}.npz', V=V, F=P, part=p, kind=k, along=al, round=ro, across=ac, **more)
    print(name, 'points', len(V), 'faces', len(F), V.min(0).round(3), V.max(0).round(3))


if __name__ == '__main__':
    build(sys.argv[1])
