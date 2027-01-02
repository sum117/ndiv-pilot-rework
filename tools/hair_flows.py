"""Paints the strands of a wig along a flow that is given in numbers: "flows" in its file."""

import numpy as np

S = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def tailpiece(comp, V):
    info = {k: (V[comp == k].min(0), V[comp == k].max(0)) for k in np.unique(comp)}
    return max((k for k in info if info[k][1][2] < 0), key=lambda k: (comp == k).sum()), info


def strands(f, a, u, r, px=0.0016):
    """Shade, lines and sheen of hair that runs along u (0 at the root, 1 at the tip). a is the angle of each texel round the flow and r how many metres one unit of it is there."""
    rng = np.random.RandomState(f['seed'])
    wrap = lambda q: (q + np.pi) % (2 * np.pi) - np.pi
    sh = np.zeros(len(a))
    ln = np.zeros(len(a))
    hi_ = np.zeros(len(a))

    def wedge(k, s, e, wd, bend):
        t = (u - s) / (e - s)
        tp = np.where((t > 0) & (t < 1), np.clip(np.sin(np.pi * np.clip(t, 0, 1) ** 0.75), 0, 1) ** 0.9, 0)
        g = wd * tp * r - np.abs(wrap(a - k - bend * (u - s))) * r
        return S(g / px + 0.5) * (tp > 0)

    n = f['streaks']
    K = (np.arange(n) + rng.uniform(-0.35, 0.35, n)) * 2 * np.pi / n
    for i, k in enumerate(K):
        s = rng.choice([0.0, 0.05, 0.12, 0.5, 0.62])
        e = min(1.12, s + rng.uniform(0.28, 0.62))
        sh = np.maximum(sh, wedge(k, s, e, f['width'] * rng.uniform(0.35, 1.0), rng.uniform(-0.12, 0.12)))
    n = f['lines']
    K = (np.arange(n) + rng.uniform(-0.4, 0.4, n)) * 2 * np.pi / n
    for k in K:
        s = rng.uniform(0.02, 0.3)
        ln = np.maximum(ln, wedge(k, s, s + rng.uniform(0.35, 0.7), f['width'] * 0.10, rng.uniform(-0.1, 0.1)))
    # the sheen: a broken zigzag band across the strands
    n = int(f['streaks'] * 1.6)
    K = (np.arange(n) + rng.uniform(-0.3, 0.3, n)) * 2 * np.pi / n
    if 'band' in f:
        uh, hw = f['band']
        for k in K:
            if rng.rand() < 0.30:
                continue
            o = uh + rng.uniform(-0.018, 0.018)
            h = hw * rng.uniform(0.35, 1.1)
            t = (u - o) / h
            tp = np.where(np.abs(t) < 1, np.clip(1 - np.abs(t), 0, 1) ** 0.8, 0)
            g = 2 * np.pi / n * 0.55 * tp * r - np.abs(wrap(a - k)) * r
            hi_ = np.maximum(hi_, S(g / px + 0.5) * (tp > 0))
    for uh, hw in f.get('bands', []):  # the same as one connected shape: long spikes towards root and tip, with gaps
        up, down, mid = rng.uniform(0.15, 1, n), rng.uniform(0.15, 1, n), rng.uniform(-0.3, 0.3, n) * hw
        on = np.interp(np.arange(n), np.linspace(0, n, 25), rng.uniform(-0.6, 1, 25)) > 0
        q = (a % (2 * np.pi)) / (2 * np.pi) * n
        i = np.floor(q).astype(int) % n
        x = np.abs(q % 1 * 2 - 1)  # 0 in the middle of a spike
        o = u - uh - mid[i]
        t = np.where(o > 0, o / down[i], -o / up[i]) / hw
        hi_ = np.maximum(hi_, S((np.clip(1 - t, 0, 1) ** 1.7 * 0.85 - x) * np.pi / n * r / px + 0.5) * on[i] * (t < 1))
    return sh, ln, hi_


def paint(c, C, V, comp, pos, nrm, cv, ck):
    """The colour of every texel. comp is the piece of the mesh each vertex is in, ck the same per texel, cv how deep a texel lies."""
    tail, info = tailpiece(comp, V)
    lo, hi = np.array(c['tie_box'])
    tie = [k for k in info if (info[k][0] > lo - 0.01).all() and (info[k][1] < hi + 0.01).all()]
    fl = np.array(c['front_line'])
    isf = pos[:, 2] > np.interp(pos[:, 1], fl[:, 0], fl[:, 1])
    zone = np.where(ck == tail, 'tail', np.where(np.isin(ck, tie), 'tie', np.where(isf, 'front', 'rear')))
    shade = np.zeros(len(pos))
    line = np.zeros(len(pos))
    light = np.zeros(len(pos))
    for f in c['flows']:
        m = zone == f['where']
        P = pos[m]
        if f['kind'] == 'down':
            ax = np.array(f['axis'])
            u = (f['from'] - P[:, 1]) / (f['from'] - f['to'])
            cx = np.array(
                [
                    [
                        y,
                        V[(comp == tail) & (abs(V[:, 1] - y) < 0.05)][:, [0, 2]].mean(0)[0],
                        V[(comp == tail) & (abs(V[:, 1] - y) < 0.05)][:, [0, 2]].mean(0)[1],
                    ]
                    for y in np.linspace(0.05, 0.95, 15)
                ]
            )
            a = np.arctan2(P[:, 0] - np.interp(P[:, 1], cx[:, 0], cx[:, 1]), -(P[:, 2] - np.interp(P[:, 1], cx[:, 0], cx[:, 2])))
            r = np.hypot(P[:, 0] - np.interp(P[:, 1], cx[:, 0], cx[:, 1]), P[:, 2] - np.interp(P[:, 1], cx[:, 0], cx[:, 2])) + 0.02
        else:
            z = np.array(f['pole'], float)
            z /= np.linalg.norm(z)
            x = np.cross([0, 1, 0] if abs(z[1]) < 0.9 else [0, 0, 1], z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            d = P - np.array(f['center'])
            dist = np.linalg.norm(d, axis=1)
            u = dist / f['to']
            a = np.arctan2(d @ x, d @ y)
            r = np.hypot(d @ x, d @ y) + 0.01
        sh, ln, hi_ = strands(f, a, u, r)
        shade[m], line[m], light[m] = sh, ln, hi_
    centre = np.array([0, 0.80, 0.03])
    out = ((pos - centre) * nrm).sum(1)
    inside = (zone != 'tail') & (zone != 'tie') & (out < -0.01)
    under = S((-nrm[:, 1] - 0.45) / 0.10)
    near = np.where(zone == 'rear', S((0.095 - np.linalg.norm(pos - np.array([0, 0.905, -0.12]), axis=1)) / 0.01), 0)
    tailtop = np.where(zone == 'tail', S((pos[:, 1] - 0.93) / 0.01) * S((pos[:, 2] + 0.19) / 0.02), 0)
    shade = np.maximum.reduce([shade, under, near, tailtop, S((cv - 0.16) / 0.05)])
    line = np.maximum(line, S((cv - 0.34) / 0.06))
    light = light * (1 - shade)
    col = np.repeat(C['base'][None], len(pos), 0)
    for k, q in ((light, 'light'), (shade, 'shade'), (line, 'line')):
        col = col * (1 - k[:, None]) + C[q] * k[:, None]
    col[inside] = C['shade'] * 0.8
    g = zone == 'tie'
    q = S((nrm[:, 1] - 0.25) / 0.1)[g][:, None]
    col[g] = C['tie'] * (1 - q) + C['tie_light'] * q
    return col
