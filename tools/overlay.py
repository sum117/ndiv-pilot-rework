import numpy as np, cv2, sys


def tris(F):
    T = []
    for f in F:
        f = f[f >= 0]
        for k in range(1, len(f) - 1):
            T.append((f[0], f[k], f[k + 1]))
    return np.array(T)


VIEWS = {
    'front': lambda V: (V[:, 0], V[:, 1]),
    'back': lambda V: (-V[:, 0], V[:, 1]),
    'left_side': lambda V: (-V[:, 2], V[:, 1]),
    'right_side': lambda V: (V[:, 2], V[:, 1]),
}


def fg(img):
    bg = np.median(img[:20].reshape(-1, 3), 0)
    d = np.abs(img.astype(int) - bg).max(2) > 18
    m = d.astype(np.uint8)
    n, l, s, _ = cv2.connectedComponentsWithStats(m)
    m = (l == 1 + np.argmax(s[1:, 4])).astype(np.uint8)
    h = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    ff = h.copy()
    cv2.floodFill(ff, None, (0, 0), 2)
    return (ff[1:-1, 1:-1] != 2).astype(np.uint8)


def sil(V, T, view, s, cx, y0, shape):
    x, y = VIEWS[view](V)
    p = np.stack([cx + s * x, y0 - s * y], 1)
    m = np.zeros(shape, np.uint8)
    for t in T:
        cv2.fillConvexPoly(m, np.round(p[t] * 16).astype(np.int32), 1, lineType=8, shift=4)
    return m


if __name__ == '__main__':
    for name in sys.argv[1:]:
        d = np.load(f'work/mesh/{name}.npz')
        V = d['V'].copy()
        T = tris(d['F'])
        V[:, 1] -= V[:, 1].min()
        V /= V[:, 1].max()
        rows = []
        for v in VIEWS:
            im = cv2.imread(f'refs/{name}/{v}.png')
            g = fg(im)
            ys, xs = np.nonzero(g)
            y0 = ys.max()
            s = ys.max() - ys.min()
            best = None
            x, _ = VIEWS[v](V)
            cx0 = (xs.min() + xs.max()) / 2 - s * (x.min() + x.max()) / 2
            for cx in np.arange(cx0 - 6, cx0 + 6.1, 1.0):
                m = sil(V, T, v, s, cx, y0 + 0.5, g.shape)
                iou = (m & g).sum() / (m | g).sum()
                if best is None or iou > best[0]:
                    best = (iou, cx, m)
            iou, cx, m = best
            print(name, v, im.shape, 'h', s, 'y0', y0, 'cx %.1f iou %.4f' % (cx, iou), 'x', xs.min(), xs.max())
            o = im.copy()
            o[(g > 0) & (m == 0)] = (0, 0, 255)
            o[(m > 0) & (g == 0)] = (255, 0, 0)
            rows.append(o)
        cv2.imwrite(f'work/look/overlay_{name}.png', np.hstack(rows))
