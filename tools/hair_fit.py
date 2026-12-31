"""Proposes the "fit" numbers of a wig: the closest place where it still covers the skull. ./py tools/hair_fit.py female_hair_bob ear_y ear_z [gap in mm]     ear_y, ear_z: top of the ear's cut-out in the wig's mesh"""

import sys, numpy as np, trimesh

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy.optimize import minimize
from tools.overlay import tris
from tools.hair_shape import skull, turn

fitted = lambda V, f: (V - [0, f['pivot_y'], 0]) @ turn(f) + f['move']
if __name__ == '__main__':
    w, ey, ez = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    gap = float(sys.argv[4]) / 1000 if len(sys.argv) > 4 else 0.007
    d = np.load(f'work/mesh/{w}.npz')
    V, T = d['V'], tris(d['F'])
    K = skull(w.split('_')[0])
    c = K['middle']
    D = K['points'] - c
    r = np.linalg.norm(D, axis=1)
    D /= r[:, None]
    mk = lambda q: dict(scale=q[0], stretch_z=q[1], pivot_y=ey, move=[0, q[2], q[3]], tilt=q[4] * 10)

    def off(q):
        m = trimesh.Trimesh(fitted(V, mk(q)), T, process=False)
        loc, i, _ = m.ray.intersects_location(c, D, multiple_hits=True)
        o = np.full(len(D), -0.05)
        np.maximum.at(o, i, np.linalg.norm(loc - c[i], axis=1) - r[i])
        return o

    def cost(q):
        o = off(q)
        e = fitted(np.array([[0, ey, ez]]), mk(q))[0] - K['ear']
        lo = np.minimum(o - gap * 0.5, 0)
        return (
            (lo**2).mean() * 4e5 + (np.clip(o - gap, -0.01, 0.02) ** 2).mean() * 3e4 + (e @ e) * 2e4 + (q[1] - 1) ** 2 * 4 + q[4] ** 2 * 0.5
        )

    s = 0.142 / (V[:, 1].max() - ey)
    s = float(sys.argv[5]) if len(sys.argv) > 5 else s
    r_ = minimize(
        cost,
        [s, 1.0, K['ear'][1], K['ear'][2] - ez * s, 0.0],
        method='Nelder-Mead',
        options=dict(
            maxfev=220,
            initial_simplex=np.array([[s, 1.0, K['ear'][1], K['ear'][2] - ez * s, 0.0]] * 6)
            + np.r_[np.zeros((1, 5)), np.diag([0.03, 0.06, 0.01, 0.01, 0.3])],
        ),
    )
    q = r_.x
    f = mk(q)
    o = off(q) * 1000
    import json

    print(
        w,
        json.dumps({k: np.round(v, 4).tolist() for k, v in f.items()}),
        'cost %.2f' % r_.fun,
        'gap mm: least %.1f, 5%% %.1f, median %.1f, 95%% %.1f' % (o.min(), *np.percentile(o, [5, 50, 95])),
    )
