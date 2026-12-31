"""Orthographic clay picture of an npz mesh with a measured grid. clay.py mesh.npz out.png view cx cy span [grid] ; view: front back left right top bottom. Units of the mesh."""

import sys, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.overlay import tris

AX = {
    'front': (0, 1, 1, 2, 1),
    'back': (0, -1, 1, 2, -1),
    'left': (2, -1, 1, 0, 1),
    'right': (2, 1, 1, 0, -1),
    'top': (0, 1, 2, 1, 1),
    'bottom': (0, 1, 2, 1, -1),
}


def render(V, T, view, cx, cy, span, N=1000, col=None):
    a, sa, b, c, sc = AX[view]
    sb = -1 if view == 'top' else 1
    S = N / span
    P = np.stack([(V[:, a] * sa - cx) * S + N / 2, N / 2 - (V[:, b] * sb - cy) * S], 1)
    D = V[:, c] * sc
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(B - A, C - A)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    L = np.array([0.3, 0.7, 0.65])
    L = L / np.linalg.norm(L)
    vn = np.zeros_like(V)
    np.add.at(vn, T.ravel(), np.repeat(n, 3, 0))
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    face = n[:, c] * sc
    o = np.argsort(D[T].mean(1))
    img = np.full((N, N, 3), 235, np.uint8)
    light = {
        'front': [0.3, 0.6, 0.7],
        'back': [-0.3, 0.6, -0.7],
        'left': [0.7, 0.6, 0.3],
        'right': [-0.7, 0.6, 0.3],
        'top': [0.3, 0.8, 0.5],
        'bottom': [0.3, -0.8, 0.5],
    }[view]
    light = np.array(light) / np.linalg.norm(light)
    for i in o:
        if face[i] <= 0:
            continue
        s = 0.35 + 0.65 * max(0, n[i] @ light)
        base = np.array((200, 205, 215)) if col is None else col[i]
        cv2.fillConvexPoly(img, np.round(P[T[i]] * 8).astype(np.int32), tuple(float(k) for k in base * s), cv2.LINE_AA, 3)
    return img, P


def grid(img, cx, cy, span, step):
    N = img.shape[0]
    S = N / span
    for k in np.arange(np.ceil((cx - span / 2) / step) * step, cx + span / 2, step):
        x = int((k - cx) * S + N / 2)
        cv2.line(img, (x, 0), (x, N), (150, 110, 60), 1)
        cv2.putText(img, '%.3g' % k, (x + 2, 12), 0, 0.4, (0, 0, 200), 1)
    for k in np.arange(np.ceil((cy - span / 2) / step) * step, cy + span / 2, step):
        y = int(N / 2 - (k - cy) * S)
        cv2.line(img, (0, y), (N, y), (150, 110, 60), 1)
        cv2.putText(img, '%.3g' % k, (2, y - 2), 0, 0.4, (0, 0, 200), 1)


if __name__ == '__main__':
    f, out, view, cx, cy, span = sys.argv[1:7]
    cx, cy, span = map(float, (cx, cy, span))
    d = np.load(f)
    V = d['V'] * (1.838 if d['V'][:, 1].max() < 1.01 else 1)
    img, _ = render(V, tris(d['F']), view, cx, cy, span)
    if len(sys.argv) > 7:
        grid(img, cx, cy, span, float(sys.argv[7]))
    cv2.imwrite(out, img)
