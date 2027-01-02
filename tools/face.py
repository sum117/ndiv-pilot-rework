"""Draws the face from curves in millimetres. Gives an RGBA picture and an iris mask in front projection."""

import sys, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project

S = 10
X0, X1, Y0, Y1 = -100, 100, -40, 150  # px per mm and the window


def smooth(P, closed=True, n=14):
    P = np.array(P, float)
    k = len(P)
    o = []
    g = (lambda i: P[i % k]) if closed else (lambda i: P[min(max(i, 0), k - 1)])
    for i in range(k if closed else k - 1):
        a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        # centripetal-like tension keeps sharp corners from overshooting
        m1, m2 = (c - a) * 0.38, (d - b) * 0.38
        o.append((2 * t**3 - 3 * t**2 + 1) * b + (t**3 - 2 * t**2 + t) * m1 + (-2 * t**3 + 3 * t**2) * c + (t**3 - t**2) * m2)
    if not closed:
        o.append(P[-1:])
    return np.concatenate(o)


def px(P):
    P = np.asarray(P, float)
    return np.stack([(P[..., 0] - X0) * S, (Y1 - P[..., 1]) * S], -1)


def poly(P):
    m = np.zeros(((Y1 - Y0) * S, (X1 - X0) * S), np.uint8)
    cv2.fillPoly(m, [np.round(px(P) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


def stroke(s):
    P = smooth(s['pts'], False)
    w = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(s['w'])), s['w'])
    d = np.gradient(P, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return poly(np.r_[P + n * w[:, None] / 2, (P - n * w[:, None] / 2)[::-1]])


def ell(cx, cy, rx, ry, a=0):
    t = np.linspace(0, 2 * np.pi, 90)
    p = np.stack([rx * np.cos(t), ry * np.sin(t)], 1)
    a = np.radians(a)
    return poly(p @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [cx, cy])


def mirror(o):
    if isinstance(o, dict) and 'pts' in o:
        return {**o, 'pts': [[-x, y] for x, y in o['pts']]}
    if isinstance(o, dict):
        return {**o, 'c': [-o['c'][0], o['c'][1]]}
    return [[-x, y] for x, y in o]


def draw(id):
    f = project.face(id)
    C = {k: np.array(v, float) for k, v in f['colors'].items()}
    h, w = (Y1 - Y0) * S, (X1 - X0) * S
    rgb = np.zeros((h, w, 3))
    al = np.zeros((h, w))
    iris = np.zeros((h, w))

    def put(m, c):
        nonlocal rgb, al
        rgb = (rgb * (al * (1 - m))[..., None] + c * m[..., None]) / np.maximum(al * (1 - m) + m, 1e-6)[..., None]
        al = al * (1 - m) + m

    def extra(k, over=False):
        """Shades ("shapes") and strokes ("lines") that only this face has: points, colour, "both" for the other side too, "over" to lie on top of eyes and brows."""
        for q in f.get(k, []):
            if q.get('over', False) == over:
                for o in (q, mirror(q)) if q.get('both') else (q,):
                    put(poly(smooth(o['pts'])) if k == 'shapes' else stroke(o), C[q['color']])

    extra('shapes')
    put(poly(smooth(f['nose'])), C['nose'])
    extra('lines')
    for m in f['mouth']:
        put(stroke(m), C['line'])
    put(stroke(f['lip']), C['crease'])
    yy = Y1 - np.arange(h) / S
    for side in (0, 1):
        e = f['eye'] if side == 0 else {k: mirror(v) for k, v in f['eye'].items()}
        sc = poly(smooth(e['white']))
        put(stroke(e['crease']), C['crease'])
        put(sc, C['white'])
        put(sc * poly(smooth(e['white_shade'])), C['white_shade'])
        i = e['iris']
        o = ell(*i['c'], *i['r']) * sc
        inn = ell(*i['c'], i['r'][0] - i['ring'], i['r'][1] - i['ring']) * sc
        put(o, C['ring'])
        t = np.clip((yy - (i['c'][1] + 0.8)) / 1.0, 0, 1)[:, None]
        put(inn * (1 - t), C['iris'])
        put(inn * t, C['iris_dark'])
        if 'glow' in e:  # the light that gathers at the lower edge of the iris
            put(ell(*e['glow']['c'], *e['glow']['r']) * inn, C['iris_light'])
        pu = ell(*e['pupil']['c'], *e['pupil']['r']) * sc
        put(pu, C['pupil'])
        iris = np.maximum(iris, o * (1 - pu))
        hl = f['highlights'][('left', 'right')[side]]
        for k, q in enumerate(hl):
            m = ell(*q) * sc
            put(m * (1.0 if k == 0 else 0.75), C['light'])
            if k == 0:
                iris = iris * (1 - m)
        put(stroke(e['lower']), C['line'])
        L = poly(smooth(e['lash']))
        put(L, C['lash'])
        iris = iris * (1 - L)
        put(poly(smooth(e['brow'])), C['brow'])
    extra('shapes', True)
    extra('lines', True)
    return rgb, al, iris


def sample(x_mm, y_mm, rgb, al, iris):
    from scipy.ndimage import map_coordinates as mc

    q = [(Y1 - y_mm) * S - 0.5, (x_mm - X0) * S - 0.5]
    k = lambda a: mc(a, q, order=1)
    b = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.6)
    A = b(al)
    pm = np.stack([k(b(rgb[..., c] * al)) for c in range(3)], -1)
    return pm, k(A), k(b(iris))


if __name__ == '__main__':
    rgb, al, iris = draw(sys.argv[1])
    o = np.array([254, 192, 166.0]) * (1 - al[..., None]) + rgb * al[..., None]
    cv2.imwrite(f'work/look/face_{sys.argv[1]}.png', np.hstack([o[..., ::-1], np.repeat(iris[..., None] * 255, 3, 2)]).astype(np.uint8))
