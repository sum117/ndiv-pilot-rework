"""A wig as plain clay: shows if a fault is in the shape or in the paint, and gives the pictures to draw a wig again over its own shape.
hair_clay.py on OUT.png WIG yaw,pitch ...     the placed wig on the bald head, with lines where the depth jumps
hair_clay.py raw DIR WIG                      the raw mesh from its four sides, 1024 x 1024 on #dedede, 780 high, like the drawings
hair_clay.py fits DIR WIG view=drawing.png ... how well new drawings cover the raw mesh (after raw). Above .98 is good
hair_clay.py take WIG view=drawing.png ...    puts new drawings in refs/, with their greys brought to the levels of medium. LEVELS='0:0,26:25,...' names others, MIRROR=1 makes right_side from left_side"""

import sys, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import hair_shape, project
from tools.overlay import fg, tris
from tools.raster import raster

SIDES = {
    'front': ((0, 0, 1), (1, 0, 0)),
    'back': ((0, 0, -1), (-1, 0, 0)),
    'left_side': ((1, 0, 0), (0, 0, -1)),
    'right_side': ((-1, 0, 0), (0, 0, 1)),
}
LEVELS = '0:0,26:25,36:44,55:60,64:72,74:77,86:86,100:100'


def draw(P, F, wig, f, r, mid, N, k, colours, inner, jump, bg):
    """Clay seen along -f. The first `wig` triangles have the first colour, `inner` darkens what is seen from inside."""
    u, S = np.cross(f, r), 2
    X = P - mid
    q = np.stack([N * S / 2 + k * S * X @ r, N * S / 2 - k * S * X @ u], -1)
    I, B, Z = raster(q[F], (N * S, N * S), depth=(X @ f)[F])
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    vn = np.zeros_like(P)
    for j in range(3):
        np.add.at(vn, F[:, j], n)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    on = I >= 0
    L = r * 0.3 + f * 0.7 + np.array([0, 0.6, 0])
    s = 0.45 + 0.55 * np.clip((vn[F[I[on]]] * B[on][:, :, None]).sum(1) @ (L / np.linalg.norm(L)), 0, 1)
    im = np.full((N * S, N * S, 3), bg, np.float32)
    im[on] = np.where((I[on] < wig)[:, None], *colours) * s[:, None] * np.where(n[I[on]] @ f < 0, inner, 1)[:, None]
    Z = np.where(on, Z, -2).astype(np.float32)
    im[cv2.dilate(Z, np.ones((3, 3))) - cv2.erode(Z, np.ones((3, 3))) > jump] = (45, 38, 36)
    return cv2.resize(im, (N, N), interpolation=cv2.INTER_AREA).astype(np.uint8)


def on(out, wig, *eyes):
    h = np.load(f'{os.environ.get("HAIR", "work/hair")}/{wig}.npz')
    top, V, T = hair_shape.head(project.split(wig)[0], True)
    P, F = np.r_[h['P'], V], np.r_[h['I'], T + len(h['P'])]
    low = min(h['P'][:, 1].min(), top - 0.3)
    span, mid = (top + 0.05 - low) * 1.08, np.array([0, (top + 0.05 + low) / 2, -0.02])
    row = []
    for e in eyes:
        y, p = np.radians([float(a) for a in e.split(',')])
        f = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
        row.append(
            draw(
                P,
                F,
                len(h['I']),
                f,
                np.array([np.cos(y), 0, -np.sin(y)]),
                mid,
                900,
                900 / span,
                ([200, 205, 215], [170, 195, 240]),
                0.55,
                0.006,
                235,
            )
        )
    k = (len(row) + 1) // 2 if len(row) > 3 else len(row)
    row += [np.full_like(row[0], 235)] * (-len(row) % k)
    cv2.imwrite(out, np.vstack([np.hstack(row[i : i + k]) for i in range(0, len(row), k)]))


def raw(where, wig):
    os.makedirs(where, exist_ok=True)
    d = np.load(f'work/mesh/{project.split(wig)[0]}_hair_{project.hair(wig).get("mesh", wig.split("_hair_")[1])}.npz')
    V, T = d['V'], tris(d['F'])
    for v, (f, r) in SIDES.items():
        im = draw(
            V,
            T,
            len(T),
            np.array(f, float),
            np.array(r, float),
            np.array([0, (V[:, 1].min() + V[:, 1].max()) / 2, 0]),
            1024,
            780 / np.ptp(V[:, 1]),
            ([160, 152, 145], [0, 0, 0]),
            0.42,
            0.014,
            222,
        )
        cv2.imwrite(f'{where}/clay_{v}.png', im)


def square(f):
    return cv2.resize(cv2.imread(f), (1024, 1024), interpolation=cv2.INTER_AREA)


def fits(where, wig, *new):
    for v, f in (a.split('=', 1) for a in new):
        m, d = fg(cv2.imread(f'{where}/clay_{v}.png')) > 0, fg(square(f)) > 0
        print(f'{v:<11} overlap {(m & d).sum() / (m | d).sum():.3f}')


def take(wig, *new):
    a, b = np.array([[float(x) for x in p.split(':')] for p in os.environ.get('LEVELS', LEVELS).split(',')]).T
    for v, f in (a.split('=', 1) for a in new):
        l = cv2.cvtColor(np.float32(square(f) / 255), cv2.COLOR_BGR2LAB)
        l[..., 0] = np.interp(l[..., 0], a, b)
        im = np.clip(cv2.cvtColor(l, cv2.COLOR_LAB2BGR) * 255, 0, 255).round().astype(np.uint8)
        os.makedirs(os.path.dirname(project.ref(wig, v)), exist_ok=True)
        cv2.imwrite(project.ref(wig, v), im)
        if v == 'left_side' and os.environ.get('MIRROR'):
            cv2.imwrite(project.ref(wig, 'right_side'), im[:, ::-1])


if __name__ == '__main__':
    {'on': on, 'raw': raw, 'fits': fits, 'take': take}[sys.argv[1]](*sys.argv[2:])
