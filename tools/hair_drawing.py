"""Reads the tones of a wig off its four drawings: brightness per texel, without the outline and without the look into the empty face."""

import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from tools.overlay import VIEWS, fg
from tools.raster import raster
from tools.viewmap import lab, nearest_fill

DIRS = {'front': (0, 0, 1), 'back': (0, 0, -1), 'left_side': (1, 0, 0), 'right_side': (-1, 0, 0)}
cv2.setNumThreads(2)
S01 = lambda x: np.clip(x, 0, 1)
ball = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))


def sample(im, x, y, how=cv2.INTER_LINEAR):
    """Values of an image at a list of pixel positions."""
    n = 2048
    k = -len(x) % n
    f = lambda a: np.pad(a, (0, k)).reshape(-1, n).astype(np.float32)
    return cv2.remap(im.astype(np.float32), f(x - 0.5), f(y - 0.5), how, borderMode=cv2.BORDER_REPLICATE).ravel()[: len(x)]


def sdf(m):
    return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)


def warp(mesh, drawn, it=160, sig=5.5, clip=9):
    """Smooth displacement that takes the mesh's silhouette to the drawn one, found at half size."""
    n = len(mesh)
    half = lambda m: (cv2.resize(m.astype(np.float32), (n // 2, n // 2), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
    mesh, drawn = half(mesh), half(drawn)
    A, D = [cv2.GaussianBlur(np.clip(sdf(m), -clip, clip), (0, 0), 0.7) for m in (mesh, drawn)]
    gy, gx = [g.astype(np.float32) for g in np.gradient(D)]
    Y, X = np.mgrid[0 : n // 2, 0 : n // 2].astype(np.float32)
    ux = uy = np.zeros_like(A)
    f = lambda im, a, b: cv2.remap(im, a, b, 1)
    for _ in range(it):
        mx, my = X + ux, Y + uy
        e = A - f(D, mx, my)
        g1, g2 = f(gx, mx, my), f(gy, mx, my)
        q = e / (g1 * g1 + g2 * g2 + 0.2)
        ux, uy = [cv2.GaussianBlur(u + q * g, (0, 0), sig) for u, g in ((ux, g1), (uy, g2))]
    d = f(drawn.astype(np.float32), X + ux, Y + uy) > 0.5
    m = mesh > 0
    return [cv2.resize(u, (n, n), interpolation=cv2.INTER_CUBIC) * 2 for u in (ux, uy)] + [(m & d).sum() / (m | d).sum()]


def clean(im, edge):
    """Brightness, with the outline and the empty face replaced by the hair next to them, and where the drawing shows hair."""
    L = lab(im)[..., 0]
    paper = L[:20].mean()
    f = (fg(im) > 0) & (L < (paper + 74) / 2)
    dark = (f & (L < 40)).astype(np.uint8)
    hole = cv2.morphologyEx(cv2.morphologyEx(dark, cv2.MORPH_CLOSE, ball(1)), cv2.MORPH_OPEN, ball(5))
    n, l, q, _ = cv2.connectedComponentsWithStats(hole)
    hole = np.isin(l, 1 + np.nonzero(q[1:, 4] > 1500)[0]).astype(np.uint8)
    hole = cv2.dilate(hole, ball(4)) & dark
    out = cv2.dilate((~f | (hole > 0)).astype(np.uint8), ball(edge)) > 0
    (L,) = nearest_fill(~out, [L])
    return np.where(out, cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), 31), L), f & (hole == 0)


def calm(V, vn, r):
    """Normals without the small folds, so that one lock reads one drawing."""
    o = vn
    for _ in range(3):
        o = np.stack(
            [
                (lambda q: q / (np.linalg.norm(q) + 1e-9))((o[i] * np.clip(o[i] @ o[k], 0, 1)[:, None]).sum(0))
                for k, i in enumerate(cKDTree(V).query_ball_point(V, r))
            ]
        )
    return o


def read(ref, V, T, pos, nrm, sel, c):
    """ref(view) is the path of a drawing, sel the calm normals. Returns brightness per texel and how well the drawings see it (0..1)."""
    S = 2

    def view(v):
        im = cv2.imread(ref(v))
        n = len(im)
        L, hair = clean(im, c.get('edge', 5))
        f = fg(im)
        ys, xs = np.nonzero(f)
        d = np.array(DIRS[v], float)
        x, y = VIEWS[v](V)
        k = (np.ptp(ys) + 1) / np.ptp(y)
        cx, cy = (xs.min() + xs.max() + 1) / 2 - k * (x.min() + x.max()) / 2, ys.max() + 1 + k * y.min()
        at = lambda P: (cx + k * VIEWS[v](P)[0], cy - k * P[:, 1])
        p = np.stack(at(V), -1) * S
        I, _, Z = raster(p[T], (n * S, n * S), depth=(V @ d)[T])
        sil = cv2.resize((I >= 0).astype(np.uint8), (n, n), interpolation=cv2.INTER_AREA)
        ux, uy, iou = warp(sil, f)
        print(v, 'overlap %.3f after warp %.3f' % ((sil & f).sum() / (sil | f).sum(), iou))
        px, py = at(pos)
        near = cv2.dilate(np.where(I >= 0, Z, -9).astype(np.float32), np.ones((5, 5)))
        vis = np.clip(2.4 - (sample(near, px * S, py * S, cv2.INTER_NEAREST) - pos @ d) / c.get('layers', 0.03), 0, 1)
        qx, qy = px + sample(ux, px, py), py + sample(uy, px, py)
        w = (
            np.clip((sel @ d - 0.10) / 0.90, 0, 1)
            * S01((nrm @ d - 0.22) / 0.18)
            * vis
            * sample(cv2.dilate(hair.astype(np.uint8), ball(c.get('edge', 5))), qx, qy)
            * (c.get('side_weight', 1.0) if 'side' in v else 1.0)
        )
        return sample(L, qx, qy, cv2.INTER_CUBIC), w

    with ThreadPoolExecutor(4) as ex:
        Ls, Ws = zip(*ex.map(view, DIRS))
    W = np.stack(Ws, 1) * [v not in c.get('without', ()) for v in DIRS]
    m = W.max(1)
    D = np.array(list(DIRS.values()), float).T
    best = (np.clip((sel @ D - 0.10) / 0.90, 0, 1) * S01((nrm @ D - 0.22) / 0.18)).max(1)
    m = np.where(m < best * 0.4, 0, m)  # hidden from the drawing that faces it: another one sees it too flat
    w = (W / (W.max(1)[:, None] + 1e-9)) ** c.get('sharp', 10)
    w /= w.sum(1, keepdims=True) + 1e-9
    return (np.stack(Ls, 1) * w).sum(1), m


def fill(L, seen, pos, nrm):
    """What no drawing sees takes the plain tone, no line, of the nearest seen places that face the same way."""
    at = lambda j: np.c_[pos[j], nrm[j] * 0.04]
    s = np.nonzero(seen & (L > 40) & (L < 66))[0][::7]
    u = np.nonzero(~seen)[0]
    few = u[::25]
    near = lambda a, b, k: cKDTree(a).query(b, k=min(k, len(a)), workers=4)
    d, i = near(at(s), at(few), 160)
    q = L[s][i].mean(1) + 15 * np.clip(d[:, 0] / 0.05, 0, 1)
    q = q[near(at(few), at(few), 1200)[1]].mean(
        1
    )  # decided over a wide patch, and plain far from the drawn hair, or a large hidden side becomes a chequerboard
    d, i = near(at(few), at(u), 12)
    w = 1 / (d + 1e-4)
    q = (q[i] * w).sum(1) / w.sum(1)
    L = L.copy()
    L[u] = np.where(q > 47, 58, 40)
    return L
