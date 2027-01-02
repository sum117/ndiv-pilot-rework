"""Rounds off a coarse mesh. An edge is split where the curve between its two ends stands off the straight line, or where the edge is long; the new point lies on that curve.
The old points stay where they are, creases stay sharp, and texture coordinates, weights and labels go along. Triangles in, triangles out."""

import numpy as np


def crease(outfit):
    """The angle above which an edge stays sharp: never on the head, soon on boots, elsewhere as the outfit says."""
    return lambda lab, head: np.where(
        head,
        180.0,
        np.where(
            np.char.startswith(lab.astype(str), 'boot') | np.char.startswith(lab.astype(str), 'sole'), 50.0, outfit.get('hard_edge', 80.0)
        ),
    )


def normals(V, T):
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    return n


def corner_normals(V, T, thr):
    """One normal per corner: the faces round the point that no crease separates from this one."""
    fn = normals(V, T)
    un = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-15)
    F = len(T)
    par = np.arange(3 * F)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    ed = {}
    for f in range(F):
        for k in range(3):
            a, b = T[f, k], T[f, (k + 1) % 3]
            ed.setdefault((min(a, b), max(a, b)), []).append((f, k))
    hard = set()
    for e, fs in ed.items():
        if len(fs) != 2 or un[fs[0][0]] @ un[fs[1][0]] < np.cos(np.radians(min(thr[fs[0][0]], thr[fs[1][0]]))):
            hard.add(e)
            continue
        for v in e:
            c = [3 * f + int(np.nonzero(T[f] == v)[0][0]) for f, _ in fs]
            a, b = find(c[0]), find(c[1])
            par[a] = b
    g = np.array([find(i) for i in range(3 * F)])
    s = np.zeros((3 * F, 3))
    P = V[T]
    ang = np.zeros((F, 3))
    for k in range(3):
        a = P[:, (k + 1) % 3] - P[:, k]
        b = P[:, (k + 2) % 3] - P[:, k]
        ang[:, k] = np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-15), -1, 1))
    np.add.at(s, g, (un[:, None] * ang[:, :, None]).reshape(-1, 3))
    n = s[g]
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
    return n.reshape(F, 3, 3), ed, hard


def ahead(V, hard):
    """For each point the next one along a ridge: on(a, b) goes from b over a to the corner behind it, or None where the ridge ends or turns off."""
    by = {}
    for a, b in hard:
        by.setdefault(a, []).append(b)
        by.setdefault(b, []).append(a)

    def on(a, b):
        d = (V[a] - V[b]) / (np.linalg.norm(V[a] - V[b]) + 1e-15)
        c = [((V[x] - V[a]) @ d / (np.linalg.norm(V[x] - V[a]) + 1e-15), x) for x in by[a] if x != b]
        return max(c)[1] if c and max(c)[0] > 0.6 else None

    return on


def once(V, T, uv, lab, thr, W, flag, gap, longest, ridges=False):
    """uv: per corner. W, flag: per point. gap: metres the curve may stand off the edge. longest: metres. ridges: hard edges become curves too, each through its neighbours."""
    cn, ed, hard = corner_normals(V, T, thr)
    on = ahead(V, hard) if ridges else None
    new = []
    Wn = []
    Fl = []
    mid = {}
    for e, fs in ed.items():
        a, b = e
        d = V[b] - V[a]
        off = np.zeros(3)
        L = np.linalg.norm(d)
        if e not in hard:
            n = [np.mean([cn[f][int(np.nonzero(T[f] == v)[0][0])] for f, _ in fs], 0) for v in e]
            n = [x / (np.linalg.norm(x) + 1e-15) for x in n]
            off = -((d @ n[0]) * n[0] - (d @ n[1]) * n[1]) / 8
            k = np.linalg.norm(off)
            off *= min(1, 0.12 * L / (k + 1e-15))
        elif ridges:
            p, n = on(a, b), on(b, a)
            off = ((V[a] - V[p] if p is not None else V[b] - V[a]) + (V[b] - V[n] if n is not None else V[a] - V[b])) / 16
            if p is None or n is None:
                off *= (p is not None) + (n is not None)
            off *= min(1, 0.15 * L / (np.linalg.norm(off) + 1e-15))
        lim = longest[a] if longest[a] < longest[b] else longest[b]
        if np.linalg.norm(off) > gap or L > lim:
            mid[e] = len(V) + len(new)
            new.append((V[a] + V[b]) / 2 + off)
            Wn.append((W[a] + W[b]) / 2)
            Fl.append(flag[a] & flag[b])
    if not new:
        return V, T, uv, lab, thr, W, flag, longest
    V2 = np.r_[V, np.array(new)]
    O = []
    U = []
    I = []
    for f in range(len(T)):
        t = T[f]
        u = uv[f]
        m = [mid.get((min(t[k], t[(k + 1) % 3]), max(t[k], t[(k + 1) % 3]))) for k in range(3)]
        um = [(u[k] + u[(k + 1) % 3]) / 2 for k in range(3)]
        n = sum(x is not None for x in m)
        if n == 0:
            q = [((t[0], u[0]), (t[1], u[1]), (t[2], u[2]))]
        else:
            c = [(t[k], u[k]) for k in range(3)]
            h = [(m[k], um[k]) for k in range(3)]
            if n == 3:
                q = [(c[0], h[0], h[2]), (h[0], c[1], h[1]), (h[2], h[1], c[2]), (h[0], h[1], h[2])]
            elif n == 1:
                k = [x is not None for x in m].index(True)
                q = [(c[k], h[k], c[(k + 2) % 3]), (h[k], c[(k + 1) % 3], c[(k + 2) % 3])]
            else:
                k = [x is None for x in m].index(True)
                a, b, z = c[k], c[(k + 1) % 3], c[(k + 2) % 3]
                hb, ha = h[(k + 1) % 3], h[(k + 2) % 3]
                q = [(z, ha, hb)]
                q += (
                    [(a, b, hb), (a, hb, ha)]
                    if np.linalg.norm(V2[a[0]] - V2[hb[0]]) < np.linalg.norm(V2[b[0]] - V2[ha[0]])
                    else [(a, b, ha), (b, hb, ha)]
                )
        for tri in q:
            O.append([x[0] for x in tri])
            U.append([x[1] for x in tri])
            I.append(f)
    I = np.array(I)
    return (
        V2,
        np.array(O),
        np.array(U),
        lab[I],
        thr[I],
        np.r_[W, np.array(Wn)],
        np.r_[flag, np.array(Fl)],
        np.r_[longest, np.array([min(longest[a], longest[b]) for a, b in mid])],
    )


def round_off(V, F, uv, lab, isheadF, ishead, W, crease, cfg):
    """uv is one row per polygon corner in F's order. crease(lab, head) gives the angle above which an edge stays sharp."""
    T = []
    U = []
    I = []
    k = 0
    for i, f in enumerate(F):
        for q in range(1, len(f) - 1):
            T.append((f[0], f[q], f[q + 1]))
            U.append((uv[k], uv[k + q], uv[k + q + 1]))
            I.append(i)
        k += len(f)
    T, U, I = np.array(T), np.array(U), np.array(I)
    thr = crease(lab[I], isheadF[I])
    tag = np.arange(len(F))[I]
    lg = np.full(len(V), cfg['longest'])
    z = cfg.get('dense')
    if z:
        lg[(np.abs(V[:, 0]) > z['x'][0]) & (np.abs(V[:, 0]) < z['x'][1]) & (V[:, 1] > z['y'][0]) & ~ishead] = z['longest']
    n0 = len(T)
    for g in cfg['gaps']:
        V, T, U, tag, thr, W, ishead, lg = once(V, T, U, tag, thr, W, ishead, g, lg)
    print('rounded off:', n0, '->', len(T), 'triangles')
    return V, T, U.reshape(-1, 2), lab[tag], isheadF[tag], ishead, W
