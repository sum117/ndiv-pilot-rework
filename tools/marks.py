"""Marks drawn from numbers: stripes and lamps, the same on both sides, laid on the surface itself.
A drawing repeats such a mark by hand in every view, so no two copies agree. Here one list of points makes it, and it keeps its width from every side.
paint.json "marks": {"mirror": "right", "clear": {accent: boxes [out from, out to, y from, y to]}, "stripes": [...], "lamps": [...]}
Points are [view, across, up] in metres. Across is the distance from the middle in front, back and top views, and towards her front in side and inner views."""

import os, numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates

_WORKERS = max(1, min(6, int(os.environ.get('NDIV_WORKERS', '4'))))

VIEWS = {
    'front': (0, 2, 1),
    'back': (0, 2, -1),
    'side': (2, 0, 1),
    'inner': (2, 0, -1),
    'top': (2, 1, 1),
}  # (axis across, axis of depth, sign)


def mirror(pos, n, L, mat, acc, source):
    """Both halves read the same half of the drawings."""
    s = {'left': 1, 'right': -1}[source]
    a = np.nonzero(pos[:, 0] * s >= 0)[0]
    b = np.nonzero(pos[:, 0] * s < 0)[0]
    f = np.array([-1, 1, 1])
    _, i = cKDTree(np.c_[pos[a], n[a] * 0.01]).query(np.c_[pos[b] * f, n[b] * f * 0.01], k=3, workers=_WORKERS)
    i = a[i]
    L[b] = L[i[:, 0]]
    mat[b] = mat[i[:, 0]]
    acc[b] = acc[i].mean(1)


def chaikin(P, it=2):
    for _ in range(it):
        P = np.vstack([P[:1], np.stack([P[:-1] * 0.75 + P[1:] * 0.25, P[:-1] * 0.25 + P[1:] * 0.75], 1).reshape(-1, 3)[1:-1], P[-1:]])
    return P


def dense(P, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0, d[-1] + step / 2, step)
    return np.stack([np.interp(t, d, P[:, k]) for k in range(3)], 1)


def draw(q, names, pos, n, lab, L, mat, acc):
    if 'mirror' in q:
        mirror(pos, n, L, mat, acc, q['mirror'])
    ax = np.abs(pos[:, 0])
    out = n[:, 0] * np.sign(pos[:, 0])
    y = pos[:, 1]
    part = np.char.rstrip(lab.astype(str), 'LRFBIOT')
    H = np.stack([ax, y, pos[:, 2]], 1)
    N = np.stack([out, n[:, 1], n[:, 2]], 1)
    half = pos[:, 0] >= 0
    for k, boxes in q['clear'].items():
        i = names.index(k)
        old = np.zeros(len(L), bool)
        t = q.get('counts', 0.5)
        t = t.get(k, 0.5) if isinstance(t, dict) else t
        for x0, x1, y0, y1 in boxes:
            old |= (ax >= x0) & (ax < x1) & (y >= y0) & (y < y1) & (acc[:, i] > t)
        box = np.zeros(len(L), bool)
        for x0, x1, y0, y1 in boxes:
            box |= (ax >= x0) & (ax < x1) & (y >= y0) & (y < y1)
        c = np.nonzero(old)[0]
        b = np.nonzero(box)[0]
        if len(c):
            old[b] = np.isfinite(cKDTree(H[c]).query(H[b], distance_upper_bound=q.get('halo', 0.002), workers=_WORKERS)[0])
        acc[box, i] = 0
        b = np.nonzero(old)[0]
        a = np.nonzero(~old & (L > 7))[0][::4]
        if len(b):
            j = a[cKDTree(np.c_[H[a], N[a] * 0.01]).query(np.c_[H[b], N[b] * 0.01], k=60, workers=_WORKERS)[1]]
            L[b] = np.median(L[j], 1)
            mat[b] = mat[j[:, 0]]

    def face(v):
        a, d, s = VIEWS[v]
        return N[:, d] * s

    def snap(v, u, h, ok):
        """The surface point that this view sees at (u, h)."""
        a, d, s = VIEWS[v]
        m = np.nonzero(ok & half & (face(v) > 0.05) & (np.abs(H[:, a] - u) < 0.004) & (np.abs(H[:, 1 if v != 'top' else 0] - h) < 0.004))[0]
        p = H[m]
        if not len(m):
            raise SystemExit(f'marks: no surface at {v} {u} {h}')
        top = (p[:, d] * s).max()
        m = m[(H[m, d] * s > top - 0.008)]
        e = np.hypot(H[m, a] - u, H[m, 1 if v != 'top' else 0] - h)
        return H[m[e.argmin()]]

    for w in q.get('stripes', []):
        i = names.index(w['accent'])
        ok = np.isin(part, w['on'])
        P = np.array([snap(v, u, h, ok) for v, u, h in w['points']])
        surf = np.nonzero(ok & half)[0]
        kd = cKDTree(H[surf])
        P = dense(chaikin(P, w.get('round', 2)), 0.0005)
        for _ in range(3):
            P = H[surf[kd.query(P)[1]]]
            for _ in range(2):
                r = np.minimum(8, np.minimum(np.arange(len(P)), np.arange(len(P))[::-1]))
                cs = np.vstack([np.zeros(3), np.cumsum(P, 0)])
                t = np.arange(len(P))
                P = (cs[t + r + 1] - cs[t - r]) / (2 * r + 1)[:, None]
        d, _ = cKDTree(P).query(H, distance_upper_bound=0.02, workers=_WORKERS)
        c = np.clip((w['width'] / 2 - d) / 0.0014 + 0.5, 0, 1) * np.isin(part, w['on'] + w.get('also', []))
        acc[:, i] = np.maximum(acc[:, i], c)
        near = (d < w['width'] / 2 + 0.002) & (c < 0.5) & np.isin(part, w['on'])
        L[near] = np.minimum(L[near], w.get('beside', 20.0))
    for w in q.get('rings', []):  # a band round the sleeve, between two distances from the middle, with a dark line on each side
        i = names.index(w['accent'])
        x0, x1 = w['x']
        ok = np.isin(part, ['arm'])
        d = np.maximum(x0 - ax, ax - x1)
        acc[ok, i] = np.maximum(acc[ok, i], np.clip(0.5 - d[ok] / 0.0014, 0, 1))
        m = ok & (d > 0) & (d < 0.0022)
        L[m] = np.minimum(L[m], w.get('beside', 4.0))
    for w in q.get('lamps', []):
        i = names.index(w['accent'])
        a, dd, s = VIEWS[w['view']]
        b = 1 if w['view'] != 'top' else 0
        ok = np.isin(part, w['on'])
        if 'disc' in w:
            u, h, r = w['disc']
            t = np.linspace(0, 2 * np.pi, 72, endpoint=False) if u else np.linspace(-np.pi / 2, np.pi / 2, 37)
            G = np.stack([u + r * np.cos(t), h + r * np.sin(t)], 1)
        else:
            G = np.array(w['shape'], float)
        if G[:, 0].min() <= 0 and a == 0:
            G = np.vstack([G, (G * [-1, 1])[::-1]])
        lo = G.min(0) - 0.012
        px = 0.0002
        sz = np.ceil((G.max(0) - lo + 0.012) / px).astype(int)
        m = np.zeros((sz[1], sz[0]), np.uint8)
        cv2.fillPoly(m, [np.round((G - lo) / px).astype(np.int32)], 1)
        sd = (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * px
        sd = cv2.GaussianBlur(sd, (0, 0), w.get('soft', 0.0012) / px)
        c = G.mean(0)
        z0 = snap(w['view'], max(c[0], 0) if a == 0 else c[0], c[1], ok)[dd]
        f = np.nonzero(
            ok
            & (face(w['view']) > w.get('facing', 0.12))
            & (H[:, a] > lo[0])
            & (H[:, a] < lo[0] + (sz[0] - 1) * px)
            & (H[:, b] > lo[1])
            & (H[:, b] < lo[1] + (sz[1] - 1) * px)
            & (np.abs(H[:, dd] - z0) < w.get('depth', 0.03))
        )[0]
        v = map_coordinates(sd, [(H[f, b] - lo[1]) / px, (H[f, a] - lo[0]) / px], order=1)
        e = lambda k: np.clip((v + k) / 0.0012 + 0.5, 0, 1)
        acc[f, i] = np.maximum(acc[f, i], e(0))
        for k, tone in reversed(w.get('rims', [[0.0022, 5.0]])):
            g = e(k) > 0.5
            L[f[g]] = tone
            mat[f[g]] = w.get('ramp', 1)


def patches(Q, pos, n, col):
    """Small striped pieces such as medal ribbons. paint.json "patches": {"view", "box": [across from, to, up from, to] on one side only, "edge", "dark", "rows": from the top, each a list of ribbons, each a list of [share of the width, colour]}."""
    for q in Q:
        a, d, s = VIEWS[q['view']]
        x0, x1, y0, y1 = q['box']
        e = q['edge']
        u, v = pos[:, a], pos[:, 1]
        m = np.nonzero((u > x0 - e) & (u < x1 + e) & (v > y0 - e) & (v < y1 + e) & (n[:, d] * s > 0.1))[0]
        col[m] = q['dark']
        h = (y1 - y0) / len(q['rows'])
        for r, row in enumerate(q['rows']):
            w = (x1 - x0) / len(row)
            for k, rib in enumerate(row):
                share = np.cumsum([0] + [c[0] for c in rib]) / sum(c[0] for c in rib)
                for (_, c), s0, s1 in zip(rib, share, share[1:]):
                    lo, hi = x0 + (k + s0 * 0.96 + 0.02) * w, x0 + (k + s1 * 0.96 + 0.02) * w
                    t = y1 - r * h
                    g = lambda z: np.clip(z / 0.0009 + 0.5, 0, 1)
                    al = (g(np.minimum(u[m] - lo, hi - u[m])) * g(np.minimum(v[m] - (t - h + e / 2), t - e / 2 - v[m])))[:, None]
                    col[m] = col[m] * (1 - al) + np.array(c, float) * al


def badges(Q, pos, n, col, ground=False):
    """Pictures made of flat shapes on a sleeve, such as a flag or chevrons. paint.json "badges": {"view", "on": "both" | "left" | "right", "clear": [across from, to, up from, to] with "plain" (the colour that hides what was there), "shapes": [[colour, [[across, up], ...]], ...]}, the later shape on top.
    Painted twice: with the ground before the clothes are drawn again, and without it on the result, so that no redrawing changes a letter or a leaf."""
    px = 0.0001
    for q in Q:
        a, d, s = VIEWS[q['view']]
        side = {'both': np.ones(len(pos), bool), 'left': pos[:, 0] > 0, 'right': pos[:, 0] < 0}[q.get('on', 'both')]
        up = n[:, d] * (s if d else s * np.sign(pos[:, 0]))
        H = np.stack([np.abs(pos[:, 0]) if a == 0 else pos[:, a], np.abs(pos[:, 0]) if q['view'] == 'top' else pos[:, 1]], 1)
        ok = side & (up > q.get('facing', 0.1))
        if ground and 'clear' in q:
            x0, x1, y0, y1 = q['clear']
            col[ok & (H[:, 0] > x0) & (H[:, 0] < x1) & (H[:, 1] > y0) & (H[:, 1] < y1)] = q['plain']
        for c, G in q['shapes']:
            G = np.array(G, float)
            lo = G.min(0) - 0.002
            w, h = np.ceil((G.max(0) + 0.002 - lo) / px).astype(int)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round((G - lo) / px).astype(np.int32)], 255)
            f = np.nonzero(ok & (H > lo).all(1) & (H < lo + (np.array([w, h]) - 1) * px).all(1))[0]
            al = map_coordinates(cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 3), (H[f, ::-1] - lo[::-1]).T / px, order=1)[:, None]
            col[f] = col[f] * (1 - al) + np.array(c, float) * al
