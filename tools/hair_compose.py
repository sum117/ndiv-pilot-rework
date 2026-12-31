"""Builds the mesh of a wig that has no Tripo mesh, from the "parts" in its file: pieces of other wigs, tufts, bands and braids. hair_compose.py female_hair_braid
All numbers are in the frame of the wig's drawings: 1.0 high, front towards +Z. Only "cap" and "swept", which follow the skull, are in metres of the body."""

import sys, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy.interpolate import PchipInterpolator, CubicSpline
from tools import project, hair_shape
from tools.overlay import tris

DRAWN, TIE, STRAND, LOCK, CAP = range(5)  # how paint_hair colours a part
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


def path(P, n):
    P = np.array(P, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return CubicSpline(s / s[-1], P)(np.linspace(0, 1, n))


def tuft(q):
    """A tail of pointed locks round one path. Each lock: [sideways, depth, share of the length, width, depth of the lock, turn outwards at the tip]."""
    n = q.get('rings', 9)
    C = path(q['path'], 40)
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
    C = path(q['path'], n)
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
    """Short hair on the skull: a sheet from the hairline [[angle round the head, y], …] up to the crown, thick at the top and thin at its edge, which has teeth."""
    n, m = q.get('columns', 56), q.get('rows', 9)
    top = hair_shape.head(body)[0]
    a = np.linspace(-180, 180, n, endpoint=False)
    y = np.interp(np.abs(a), *np.array(q['hairline'], float).T) - q.get('teeth', 0) * (np.arange(n) % 2)
    t = np.linspace(0, 1, m)
    r = np.radians(a)
    V = np.stack(
        [
            np.stack([0.10 * np.sin(r) * np.cos(u * 1.5), y + (top - y) * np.sin(u * 1.5), 0.12 * np.cos(r) * np.cos(u * 1.5) - 0.014], -1)
            for u in t
        ]
    ).reshape(-1, 3)
    V, _ = hair_shape.onto(body, V, np.repeat(q['thick'] * np.minimum(1, 0.3 + t * 2), n))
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
            c, up = hair_shape.onto(body, path(l['path'], n) * [s, 1, 1], np.interp(t, np.linspace(0, 1, len(l['lift'])), l['lift']))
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
            else braid(q['braid'])
        )
        V, F = (V, F) if 'from' in q else outward(V, F)
        V = (V - fit['move']) @ np.linalg.inv(hair_shape.turn(fit)) + [0, fit['pivot_y'], 0] if 'cap' in q or 'swept' in q else V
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
                        else CAP
                        if 'cap' in q
                        else DRAWN,
                    ),
                    a[0] if a else np.zeros(len(V)),
                    a[1] if a else np.zeros(len(V)),
                )
            )
    V, F = join(out)
    L = max(len(f) for f in F)
    P = np.full((len(F), L), -1, int)
    for i, f in enumerate(F):
        P[i, : len(f)] = f
    p, k, al, ro = [np.concatenate(a) for a in zip(*att)]
    np.savez(f'{project.ROOT}/work/mesh/{name}.npz', V=V, F=P, part=p, kind=k, along=al, round=ro)
    print(name, 'points', len(V), 'faces', len(F), V.min(0).round(3), V.max(0).round(3))


if __name__ == '__main__':
    build(sys.argv[1])
