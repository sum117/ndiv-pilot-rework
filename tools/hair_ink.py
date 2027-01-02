"""Paints a wig stroke by stroke on its finished shape. The hair is unrolled to one flat sheet, like the label of a bottle: a stroke runs over it from root to tip without a seam, and looks straight from every side.
hair_ink.py OUT.png WIG [u0,u1,v0,v1]: the painted wig and its clay as this sheet, with a grid in millimetres to read the points of the strokes from. HAIR and LOOK name other folders, as hair_try uses them."""

import sys, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.raster import raster

S = 6  # pixels per millimetre
FINE = 4  # fillPoly takes parts of a pixel as whole numbers
R, LOW, AXIS = 135.0, 1700.0, -14.0  # radius of the sheet, the height where the ball of the head begins, and its middle from back to front


def sheet(W):
    """Metres on the placed head to millimetres on the sheet. u runs from the middle of the face to her left ear (212) and the back (424), v is the height up to LOW and then goes on over the head (the crown is at 1912). Also how far out each point lies, and the way out."""
    q = W * 1000 - [0, 0, AXIS]
    up = np.maximum(q[:, 1] - LOW, 0)
    flat = np.hypot(q[:, 0], q[:, 2])
    o = np.stack([q[:, 0], up, q[:, 2]], 1)
    far = np.linalg.norm(o, axis=1)
    return np.arctan2(q[:, 0], q[:, 2]) * R, np.where(up > 0, LOW + R * np.arctan2(up, flat), q[:, 1]), far, o / (far[:, None] + 1e-9)


def flat(W, T, box, s=S):
    """The sheet seen from outside: triangle, place in it and distance per pixel. box [u0, u1, v0, v1]."""
    u, v, far, _ = sheet(W)
    t = u[T]
    t = t[:, :1] + (t - t[:, :1] + np.pi * R) % (2 * np.pi * R) - np.pi * R
    ok = np.ptp(t, axis=1) < np.pi * R * 0.6
    at = lambda k: np.stack([(t + k * 2 * np.pi * R - box[0]) * s, (box[3] - v[T]) * s], -1)
    P, K = np.concatenate([at(k) for k in (-1, 0, 1)]), np.tile(np.arange(len(T)), 3)
    size = (int((box[3] - box[2]) * s), int((box[1] - box[0]) * s))
    k = np.nonzero(np.tile(ok, 3) & (P.max(1) > 0).all(1) & (P.min(1) < [size[1], size[0]]).all(1))[0]
    I, B, Z = raster(P[k], size, far[T][K[k]])
    return np.where(I >= 0, K[k][I], -1), B, Z


def curve(p, n=24):
    """A smooth line through the points."""
    p = np.array(p, float)
    q = np.r_[[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]]
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    a = [
        0.5
        * (
            2 * q[i]
            + (q[i + 1] - q[i - 1]) * t
            + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t**2
            + (3 * q[i] - q[i - 1] - 3 * q[i + 1] + q[i + 2]) * t**3
        )
        for i in range(1, len(q) - 2)
    ]
    return np.r_[np.concatenate(a), p[-1:]]


def band(p, mm):
    """A glint: a narrow band along the points with pointed teeth up and down, long and short ones in turn. mm(points) says how many millimetres of hair one millimetre of the sheet is there, to the side and up."""
    c = curve(p)
    rng = np.random.RandomState(int(abs(np.array(p)).sum()) % 99991)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0) * mm(c)[1:], axis=1))]
    n = max(2, int(round(t[-1] / 5.5)))
    at = np.r_[0, np.cumsum(rng.uniform(0.75, 1.25, 2 * n))]
    at = at / at[-1] * t[-1]
    x = np.stack([np.interp(at, t, c[:, i]) for i in (0, 1)], -1)
    end = np.minimum(1, np.minimum(np.arange(2 * n + 1), np.arange(2 * n + 1)[::-1]) / 3)
    edge = []
    for side in (1, -1):
        long = np.where((np.arange(2 * n + 1) // 2 + (side > 0)) % 2, rng.uniform(8, 17, 2 * n + 1), rng.uniform(3, 6, 2 * n + 1))
        high = np.where(np.arange(2 * n + 1) % 2, long, 1.6) * (0.35 + 0.65 * end) * (end > 0)
        edge.append(x + np.stack([0 * high, side * high / mm(x)[:, 1]], -1))
    return np.r_[edge[0], edge[1][::-1]]


def plumb(c, far):
    """Moves the points of a line sideways so that it looks even from the front (behind: from the back). The hair has bumps of 1 to 6 mm, and a line that is smooth on the sheet follows them like a crack. far(points) is the distance of the hair."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    g = np.exp(-0.5 * ((s[:, None] - s) / 16) ** 2) * np.gradient(s)
    x = s - s[:, None]  # a straight line through the neighbours, or the ends would bend
    m0, m1, m2 = g.sum(1), (g * x).sum(1), (g * x * x).sum(1)
    even = lambda a: ((g * (m2[:, None] - m1[:, None] * x)) @ a) / (m0 * m2 - m1 * m1 + 1e-9)
    a = np.degrees(c[:, 0] / R)
    a = (a + 180) % 360 - 180
    back = np.abs(a) > 97
    b = np.where(back, np.where(a > 0, a - 180, a + 180), a)
    lean = np.tan(np.radians(b * 0.7)) * np.clip((105 - np.abs(b)) / 25, 0, 1) * np.clip(np.abs(np.abs(a) - 97) / 12, 0, 1)
    out = c.copy()
    for _ in range(3):
        d = far(out)
        out[:, 0] = c[:, 0] - R * np.clip(d - even(far(c)), -5, 5) / np.maximum(d, 40) * lean
    g = np.exp(-0.5 * ((s[:, None] - s) / 5) ** 2) * np.gradient(s)
    return c + np.c_[np.clip(g @ (out[:, 0] - c[:, 0]) / g.sum(1), -5, 5), 0 * s]  # the edge of a lock below the line is no bump


def outline(stroke, far=None, mm=lambda c: np.stack([np.cos(np.clip((c[:, 1] - LOW) / R, 0, 1.3)), np.ones(len(c))], 1)):
    """The shape of a stroke [tone, width, points]: a line that swells from its start and runs out in a point. Width 0 is a filled area with a round edge, null one with corners, "band" a glint with teeth along the points. mm: near the crown the sheet is stretched sideways."""
    _, wide, p = stroke
    if wide == 'band':
        return band(p, mm)
    if wide is None:
        return np.array(p, float)
    if not wide:
        return curve([*p, p[0]])
    c = curve(p) if far is None else plumb(curve(p), far)
    k = mm(c)
    d = np.gradient(c, axis=0) * k
    d = d[:, ::-1] * [-1, 1] / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0) * k[1:], axis=1))]
    t = t / t[-1]
    h = wide / 2 * (np.minimum(1, t / 0.15) * np.minimum(1, (1 - t) / 0.55))[:, None] ** 0.7
    return np.r_[c + d * h / k, (c - d * h / k)[::-1]]


def outer(W, T, box):
    """The distance of the outermost hair, calm and as it is."""
    _, _, Z = flat(W, T, box)
    sharp = cv2.dilate(Z, np.ones((3, 3)))
    hair = (sharp > 0).astype(np.float32)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 3)
    return np.where(blur(hair) > 0.02, blur(sharp * hair) / np.maximum(blur(hair), 0.02), 0).astype(np.float32), sharp


look = lambda a, x, y: np.concatenate(
    [cv2.remap(a, x[i : i + 30000, None], y[i : i + 30000, None], 1)[:, 0] for i in range(0, len(x), 30000)]
)
put = lambda box, u, v: (((u - box[0]) * S - 0.5).astype(np.float32), ((box[3] - v) * S - 0.5).astype(np.float32))


def buried(W, T):
    """How many millimetres of hair and air lie outside each point."""
    u, v, far, _ = sheet(W)
    box = [-np.pi * R - 30, np.pi * R + 30, np.floor(v.min()) - 5, 1915]
    return look(outer(W, T, box)[0], *put(box, u, v)) - far


def steps(Z, box, step=1.2, line=0.9, shade=3.0, without=()):
    """Line and shade where one lock lies on another, from the sheet of distances Z: on the lower side of each step that is higher than `step` millimetres, `line` and `shade` millimetres wide. A surface that only leans has as much above a place as below it, and gets none. without [[u0, u1, v0, v1], …]: places that get none."""
    hair = Z > 0
    Z = np.where(hair, Z, 0).astype(np.float32)
    out = np.zeros((2, *Z.shape), np.float32)
    scale = np.clip(np.round(Z / R * 2) / 2, 0.5, 2.5)
    for k in np.unique(scale[hair]):  # far out one millimetre of the sheet is more hair
        for i, wide in enumerate((line, shade)):
            e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(round(wide * S / k)) + 1, 2 * int(round(wide * S)) + 1))
            up, low = cv2.dilate(Z, e) - Z, Z - cv2.erode(np.where(hair, Z, 1e4).astype(np.float32), e)
            _, l, size, _ = cv2.connectedComponentsWithStats((up - np.minimum(low, up) > step * (1 + 0.5 * i)).astype(np.uint8))
            a = ((l > 0) & (size[l, 4] > 12 * S * S)).astype(np.float32)  # dots where two layers touch
            a = cv2.GaussianBlur(a, (0, 0), 0.28 * S * (1 + i))
            out[i] = np.where(scale == k, np.clip((a - 0.5) * 3 + 0.5, 0, 1), out[i])
    out[:, : int((box[3] - 1880) * S)] = 0  # on the crown the sheet comes together in one point
    for u0, u1, v0, v1 in without:
        out[:, int((box[3] - v1) * S) : int((box[3] - v0) * S), int((u0 - box[0]) * S) : int((u1 - box[0]) * S)] = 0
    return out


def across(P, W, T):
    """Where the points P lie across a hanging lock W, T, from -1 to 1, half its width there in millimetres, and how far down the lock they are, from 0 to 1."""
    from scipy.ndimage import gaussian_filter1d

    Q = W[T].mean(1)
    Y = np.arange(Q[:, 1].max(), Q[:, 1].min(), -0.005)
    M = np.full((len(Y), 5), np.nan)
    d = np.array([1.0, 0])
    for i, y in enumerate(Y):
        q = Q[np.abs(Q[:, 1] - y) < 0.01][:, [0, 2]]
        if len(q) > 4:
            e = np.linalg.eigh(np.cov(q.T))[1][:, 1]
            d = e * np.sign(e @ d + 1e-9)
            lo, hi = np.percentile((q - q.mean(0)) @ d, (2, 98))
            M[i] = [*(q.mean(0) + d * (lo + hi) / 2), *d, (hi - lo) / 2]
    ok = ~np.isnan(M[:, 0])
    M = np.stack([gaussian_filter1d(np.interp(-Y, -Y[ok], m[ok]), 3) for m in M.T], 1)
    c = np.stack([np.interp(-P[:, 1], -Y, m) for m in M.T], 1)
    return ((P[:, [0, 2]] - c[:, :2]) * c[:, 2:4]).sum(1) / (c[:, 4] + 0.0015), c[:, 4] * 1000, (Y[0] - P[:, 1]) / (Y[0] - Y[-1])


def draw(on, W, T, UV, C, ink, over=None, under=2.0):
    """Colours for the pixels `on` of the texture. ink: strokes [[tone, width, [[u, v], …]], …] for her left half, the other half mirrors them. For a wig whose sides differ it is {"strokes": […], "steps": {…}}, with u from -424 (the back, on her right) over 0 to 424, and the numbers for steps(). Its "free" [height, width] finds thin locks that get a line of their own (strands in hair_shape.py), and "lit" [[u0, u1, v0, v1], …] are places that stay free of the shadow of other hair. The first strokes lie lowest, and below them all is base. What looks at the head is shade, and so is hair that lies more than `under` millimetres below other hair. over: the number of the free lock each point belongs to, or 0. Free locks cross other hair on the sheet, so they get no strokes, but a line and a shade of their own from end to end."""
    strokes, edges = (ink, None) if isinstance(ink, list) else (ink['strokes'], ink.get('steps', {}))
    n = len(on)
    I, B, _ = raster(np.stack([UV[..., 0] * n, (1 - UV[..., 1]) * n], -1), (n, n))
    I = np.where(I < 0, 0, I)[on]
    w = B[on][:, :, None]
    P = (W[T[I]] * w).sum(1)
    F = np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]])
    vn = np.zeros_like(W)
    np.add.at(vn, T.ravel(), np.repeat(F, 3, 0))  # calm, or the edge of the shade would follow the triangles
    for _ in range(3):
        m = vn[T].mean(1)
        vn = np.zeros_like(W)
        np.add.at(vn, T.ravel(), np.repeat(m, 3, 0))
    N = (vn[T[I]] * w).sum(1)
    u, v, far, out = sheet(P)
    top = np.floor(v.min()) - 5
    col = np.tile(C['base'], (len(P), 1)).astype(float)
    if edges is None:
        box = [-10, np.pi * R + 10, top, 1915]
        deep = np.zeros(len(P))
        for side in (1, -1):
            k = side * u >= 0
            Z = outer(W * [side, 1, 1], T[:, ::side], box)[0]
            deep[k] = look(Z, *put(box, side * u[k], v[k])) - far[k]
        u, more, near = np.abs(u), {}, np.ones(len(P))
    else:
        box = [-np.pi * R - 30, np.pi * R + 30, top, 1915]
        Z, sharp = outer(W, T, box)
        x, y = put(box, u, v)
        deep = look(Z, x, y) - far
        near = np.clip(3 - deep / 3, 0, 1)  # what lies further in gets no strokes: they belong to the hair above it
        a = np.abs((F * sheet(W[T].mean(1))[3]).sum(1)) / (np.linalg.norm(F, axis=1) + 1e-12)
        a = np.bincount(T.ravel(), np.repeat(a, 3), len(W)) / np.maximum(np.bincount(T.ravel(), minlength=len(W)), 1)
        rim = np.clip((0.55 - (a[T[I]] * w[..., 0]).sum(1)) / 0.15, 0, 1)
        near = near * (1 - rim)  # nor does a rim that stands edgewise on the sheet: they would smear over it
        line, shade = steps(sharp, box, **edges)
        col += (C['shade'] - col) * (near * look(shade, x, y))[:, None]
        wide = cv2.GaussianBlur(np.where(Z > 0, Z, R), (0, 0), 4 * S)

        def mm(c):
            far = look(wide, *put(box, np.clip(c[:, 0], box[0] + 1, box[1] - 1), np.clip(c[:, 1], box[2] + 1, box[3] - 1))) / R
            return np.stack([far * np.cos(np.clip((c[:, 1] - LOW) / R, 0, 1.3)), np.where(c[:, 1] > LOW, far, 1)], 1)

        more = dict(mm=mm)
        size = lambda a: np.linalg.norm(a, axis=1).sum()
        texel = 1000 / n * np.sqrt(size(F) / np.abs(np.linalg.det(UV[:, 1:] - UV[:, :1])).sum())
    hair = np.where(Z > 0, Z, cv2.GaussianBlur(Z, (0, 0), 12) / (cv2.GaussianBlur((Z > 0).astype(np.float32), (0, 0), 12) + 1e-6))
    hair = cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 2 * S)
    dist = lambda c: look(hair, *put(box, np.clip(c[:, 0], box[0] + 1, box[1] - 1), np.clip(c[:, 1], box[2] + 1, box[3] - 1)))
    for s in strokes:
        o = outline(s, dist, **more)
        b = [np.floor(o[:, 0].min()) - 2, np.ceil(o[:, 0].max()) + 2, np.floor(o[:, 1].min()) - 2, np.ceil(o[:, 1].max()) + 2]
        a = np.zeros((int((b[3] - b[2]) * S), int((b[1] - b[0]) * S)), np.uint8)
        cv2.fillPoly(a, [np.round((o * [1, -1] + [-b[0], b[3]]) * S * 2**FINE).astype(np.int32)], 255, cv2.LINE_AA, FINE)
        a = a.astype(np.float32) if edges is None else cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.4 * texel * S)  # no stairs
        for turn in (0,) if edges is None else (-1, 0, 1):  # a stroke may run over the back from one side to the other
            q = u + turn * 2 * np.pi * R
            k = np.nonzero((q > b[0]) & (q < b[1]) & (v > b[2]) & (v < b[3]))[0]
            if len(k):
                col[k] += (C[s[0]] - col[k]) * (near[k] * look(a, *put(b, q[k], v[k])) / 255)[:, None]
    if edges is not None:
        col += (C['line'] - col) * (near * look(line, x, y))[:, None]
    step = lambda a, lo, soft: np.clip((a - lo) / soft + 0.5, 0, 1)

    def hidden(N, out, deep, free):
        turned = -(N * out).sum(1) / (np.linalg.norm(N, axis=1) + 1e-12)
        low = step(deep, under, 1.0) * step(-deep, -free, 2)  # a free lock far outside throws no shade
        return np.maximum(
            np.minimum(step(turned, 0.15, 0.06), step(deep, 0.8, 0.5)), low
        )  # the rim of a lock turns in too, but lies outside

    if edges is None:
        hid = hidden(N, out, deep, 1e4)
    else:  # yes or no for each point with its neighbours, or folds in a lock come out as blotches
        a = hidden(vn, sheet(W)[3], buried(W, T), 14)
        many = np.maximum(np.bincount(T.ravel(), minlength=len(W)), 1)
        for _ in range(12):
            a = np.bincount(T.ravel(), np.repeat(a[T].mean(1), 3), len(W)) / many
        hid = step((a[T[I]] * w[..., 0]).sum(1), 0.5, 0.12)
        hid = np.maximum(hid, rim * step(deep, 1.5, 1))
        for u0, u1, v0, v1 in ink.get('lit', []):
            hid[(u > u0) & (u < u1) & (v > v0) & (v < v1)] = 0
    col += (C['shade'] - col) * hid[:, None]
    for i in range(1, over.max() + 1 if over is not None else 1):
        a = (over[T] == i).all(1)
        k = np.nonzero(a[I])[0]
        r, half, t = across(P[k], W, T[a])
        thin = np.interp(t, [0, 0.15, 0.85, 1], [0.2, 1, 1, 0.1]) * np.clip((half - 2) / 2, 0, 1)  # the line, none on a wisp
        mine = np.tile(C['base'], (len(k), 1)).astype(float)
        mine += (C['shade'] - mine) * step(-r, 0.45, max(0.8, 1.2 * texel) / np.maximum(half, 1))[:, None]
        mine += (C['line'] - mine) * step(0.8 * thin - np.abs(r - 0.2) * half, 0, max(0.5, 1.2 * texel))[:, None]
        col[k] += (mine - col[k]) * np.clip(t / 0.06, 0, 1)[:, None]
    return col


def grid(out, wig, box='-10,434,1380,1915', s=3):
    """The paint and the clay above each other as sheets, a line every 10 mm, a red one every 50."""
    h = np.load(f'{os.environ.get("HAIR", "work/hair")}/{wig}.npz')
    tex = cv2.imread(f'{os.environ.get("LOOK", "work/look")}/{wig}.png')
    box, s = [float(x) for x in box.split(',')], float(s)
    P, T, n = h['P'], h['I'], len(tex)
    I, B, _ = flat(P, T, box, s)
    on = I >= 0
    mix = lambda a: (a[T[I[on]]] * B[on][:, :, None]).sum(1)
    x, y = np.clip((mix(h['UV']) * n).astype(int), 0, n - 1).T
    paint = np.full((*I.shape, 3), 255, np.uint8)
    clay = paint.copy()
    paint[on] = tex[y, x]
    N, way = mix(h['N']), sheet(mix(P))[3]
    side = np.stack([way[:, 2], 0 * way[:, 0], -way[:, 0]], 1)
    clay[on] = (70 + 170 * np.clip((N * (0.7 * way + 0.5 * side + [0, 0.4, 0])).sum(1), 0, 1))[:, None]
    for im in (paint, clay):
        for g in np.arange(np.ceil(box[0] / 10) * 10, box[1], 10):
            x = int((g - box[0]) * s)
            cv2.line(im, (x, 0), (x, len(im)), (0, 0, 255) if g % 50 == 0 else (200, 80, 0), 1)
            cv2.putText(im, str(int(g)), (x + 1, 12), 0, 0.42, (0, 0, 200), 1)
        for g in np.arange(np.ceil(box[2] / 10) * 10, box[3], 10):
            y = int((box[3] - g) * s)
            cv2.line(im, (0, y), (im.shape[1], y), (0, 0, 255) if g % 50 == 0 else (200, 80, 0), 1)
            cv2.putText(im, str(int(g)), (1, y - 1), 0, 0.42, (0, 0, 200), 1)
    cv2.imwrite(out, np.vstack([paint, clay]))


if __name__ == '__main__':
    grid(*sys.argv[1:])
