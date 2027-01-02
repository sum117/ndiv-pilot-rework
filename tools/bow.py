"""A ribbon bow on a hairstyle: a mesh of its own, so that the dye for the hair leaves its colour alone. "bow" in the wig's JSON: "at" [angle, height] (degrees from the middle of the face to her left, and metres), "turn" the direction it faces, "size" and "color".
export_glb.py puts it on every model that wears the wig, and it follows the head."""

import numpy as np, cv2
from scipy.interpolate import PchipInterpolator

S = 256  # the side of each of the four fields of the picture
MM = 0.001
# the two edges of each wing from the knot outwards, and how far its far end swells: millimetres in the plane of the bow, x away from the knot
WINGS = {
    'upper': ([[0, 3], [13, 19], [31, 40]], [[0, -1], [11, -2], [22, -2]], 3),
    'lower': ([[0, 1], [12, -1], [21, -3]], [[0, -3], [6, -17], [15, -33]], 7),
}
TAILS = [([[0, 0], [7, -24], [17, -47], [30, -72]], 9.5), ([[0, 0], [-1, -26], [-3, -54], [-2, -82]], 9)]


def along(points, n):
    q = np.array(points, float)
    return PchipInterpolator(np.linspace(0, 1, len(q)), q)(np.linspace(0, 1, n))


def picture(color):
    """Four fields: upper wing, lower wing, tail, knot. u from the knot outwards, v across."""
    c = np.array([int(color[i : i + 2], 16) for i in (5, 3, 1)], float)
    tone = lambda f: tuple(float(x) for x in np.clip(c * f, 0, 255))
    K = 4
    im = np.zeros((2 * S * K, 2 * S * K, 3), np.float32)
    line, shade = tone(0.38), tone(0.72)
    for k in range(4):
        f = np.zeros((S * K, S * K, 3), np.float32)
        f[:] = tone(1)
        p = lambda *q: np.int32(np.array(q) * S * K)
        draw = lambda q, w: cv2.polylines(f, [p(*q)], False, line, int(w * K), cv2.LINE_AA)
        if k < 2:
            cv2.fillPoly(f, [p([0, 0], [0.34, 0.3], [0.2, 0.42], [0.55, 0.55], [0.22, 0.6], [0.36, 0.8], [0, 1])], shade)
            cv2.fillPoly(f, [p([0.1, 1], [0.5, 0.84], [1, 0.8], [1, 1])], shade)
            draw([[0, 0.45], [0.2, 0.47], [0.44, 0.5]], 4)
            draw([[0, 0.7], [0.16, 0.7], [0.3, 0.74]], 4)
            draw([[0, 0], [1, 0], [1, 1], [0, 1]], 14)
        elif k == 2:
            cv2.fillPoly(f, [p([0, 0], [0.2, 0], [0.1, 1], [0, 1])], shade)
            cv2.fillPoly(f, [p([0.1, 0.72], [1, 0.72], [1, 1], [0.1, 1])], shade)
            draw([[0, 0], [1, 0], [1, 1], [0, 1]], 24)
        else:
            cv2.fillPoly(f, [p([0, 0.66], [1, 0.66], [1, 1], [0, 1])], shade)
            draw([[0, 0.04], [1, 0.04]], 20)
            draw([[0, 0.96], [1, 0.96]], 20)
        y, x = divmod(k, 2)
        im[y * S * K : (y + 1) * S * K, x * S * K : (x + 1) * S * K] = f
    return cv2.resize(im, (2 * S, 2 * S), interpolation=cv2.INTER_AREA).round().astype(np.uint8)


def sheet(P, field, flip):
    """Triangles, normals and texture places of a grid of points [along, across, 3]."""
    h, w = P.shape[:2]
    i = np.arange(h * w).reshape(h, w)
    a, b, c, d = [k.ravel() for k in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1])]
    T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    T = T[:, ::-1] if flip else T
    V = P.reshape(-1, 3)
    n = np.zeros_like(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    [np.add.at(n, T[:, k], fn) for k in range(3)]
    u, v = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing='ij')
    y, x = divmod(field, 2)
    e = 1.5 / S  # stays off the border to the next field
    uv = np.stack([(x + e + u * (1 - 2 * e)) / 2, (y + e + v * (1 - 2 * e)) / 2], -1)
    return V, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12), uv.reshape(-1, 2), T


def bow(q, W, T, axis=(0.0, -0.035)):
    """Points, normals, texture places and triangles of the bow on the hair W, T."""
    import trimesh

    hair = trimesh.Trimesh(W, T, process=False)
    way = lambda a: np.array([np.sin(np.radians(a)), 0, np.cos(np.radians(a))])

    def outside(a, y):
        """How far the hair reaches from the middle of the head in the direction a."""
        o = np.array([[axis[0], y, axis[1]]])
        p = hair.ray.intersects_location(o, way(a)[None], multiple_hits=True)[0]
        return np.linalg.norm(p - o, axis=1).max() if len(p) else np.nan

    a, y = q['at']
    size = q.get('size', 1) * MM
    r = np.nanmedian([outside(a + i, y + j) for i in (-4, 0, 4) for j in (-0.006, 0, 0.006)])
    at = np.array([axis[0], y, axis[1]]) + way(a) * (r + 3.5 * MM)
    out = way(q.get('turn', a))
    side = np.cross([0, 1, 0], out)
    up = np.array([0, 1.0, 0])
    place = lambda X, Y, Z: at + size * (X[..., None] * side + Y[..., None] * up + Z[..., None] * out)
    parts = []

    def both(X, Y, Z, D, field, sg):
        """The front and the back of a flat part, D apart."""
        for k in (1, -1):
            parts.append(sheet(place(sg * X, Y, Z + k * D), field, (sg * k) < 0))

    n, m = 13, 9
    s, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing='ij')
    for field, (A, B, swell) in enumerate(WINGS.values()):
        A, B = along(A, n)[:, None], along(B, n)[:, None]
        G = A * (1 - t[..., None]) + B * t[..., None]
        G = G + (s**3 * np.sin(np.pi * t) * swell)[..., None] * [1, 0]
        D = 3.2 * np.sin(np.pi * t) ** 0.7 * np.sin(np.pi * np.clip(s, 0, 1) ** 0.7) ** 0.6
        for sg in (1, -1):
            both(G[..., 0], G[..., 1], q.get('lift', 0.35) * G[..., 0] + 1.5, D, field, sg)
    n, m = 15, 3
    for k, (C, w) in enumerate(TAILS):
        C = along(C, n)
        d = np.gradient(C, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        t = np.linspace(-0.5, 0.5, m)
        wide = w * np.linspace(0.55, 1, n)
        G = C[:, None] + (t[None, :, None] * wide[:, None, None]) * np.c_[-d[:, 1], d[:, 0]][:, None]
        G[-1, :, 1] += t * w * 0.7  # the slanting cut
        # lies on the hair below the knot
        Z = np.zeros((n, m))
        for i, h in enumerate(C[:, 1] * size + at[1]):
            p = place(G[i, :, 0], G[i, :, 1], np.zeros(m))
            b = np.degrees(np.arctan2(p[:, 0] - axis[0], p[:, 2] - axis[1]))
            d_ = [outside(e, h) - np.hypot(g[0] - axis[0], g[2] - axis[1]) for e, g in zip(b, p)]
            Z[i] = np.nanmax(d_) / size + 2.5 if np.isfinite(d_).any() else 2.5
        z = np.maximum.accumulate(np.convolve(np.pad(Z[:, 0], 2, 'edge'), np.ones(5) / 5, 'valid'))
        both(G[..., 0], G[..., 1], np.repeat(np.clip(z, 1, 22)[:, None], m, 1) + k, np.array([0, 0.7, 0]) * np.ones((n, 1)), 2, 1)
    a, b = np.meshgrid(np.linspace(-np.pi, np.pi, 13), np.linspace(0, np.pi, 7), indexing='ij')
    parts.append(sheet(place(4.2 * np.sin(b) * np.sin(a), 6 * np.cos(b), 2.5 + 4.5 * np.sin(b) * np.cos(a)), 3, False))
    c = np.cumsum([0] + [len(p[0]) for p in parts])
    P, N, UV = [np.concatenate([p[k] for p in parts]) for k in range(3)]
    I = np.concatenate([p[3] + o for p, o in zip(parts, c)])
    f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
    keep = np.linalg.norm(f, axis=1) > 1e-12
    return P, N, UV, I[keep]
