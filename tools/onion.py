"""Onion skin: the drawing, the untouched source mesh and the finished body over each other, with the widths that differ.
onion.py female_casual out.png      blue: the mesh as it came, green: our body before the pose, red: the A-pose we ship, yellow: that body standing in the game's idle"""

import sys, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project
from tools.rig import *
from tools.raster import Body
from tools.overlay import fg, sil, tris, VIEWS
from tools.gltfrig import Rig
from tools.armcheck import game_pose, hips


def section(V, T, p, n):
    """Points where the plane through p cuts the triangles."""
    d = (V - p) @ n
    out = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = T[:, a], T[:, b]
        m = d[i] * d[j] < 0
        t = (d[i] / (d[i] - d[j] + 1e-15))[m]
        out.append(V[i[m]] + (V[j[m]] - V[i[m]]) * t[:, None])
    return np.concatenate(out)


def main(id, out):
    o = project.outfit(id)
    b, _ = project.split(id)
    H = project.body(id)['height']
    d = np.load(f'work/mesh/{b}_{o["mesh"]}.npz')
    S0 = d['V'] * H
    T0 = tris(d['F'])
    B = Body(id)
    r = PilotRig(id)
    J0 = {k: v.copy() for k, v in r.j.items()}
    A, W = weights(id, r)
    names = r.names
    ual = Rig('out/UAL1_Standard.glb')
    q = game_pose(ual, names, r.Q, 'Idle_Loop', 0)
    I = skin(A, W, r, r.world(q, {'pelvis': hips(ual, r.T['pelvis'], 'Idle_Loop', 0)}))
    I = I - [0, I[:, 1].min(), 0]
    ims = []
    for view in ('front', 'back', 'left_side'):
        im = cv2.imread(project.ref(id, view))
        g = fg(im)
        ys, xs = np.nonzero(g)
        y0 = ys.max()
        s = (ys.max() - ys.min()) / H
        hd = ys < ys.min() + 0.10 * (ys.max() - ys.min())
        cx = (xs[hd].min() + xs[hd].max()) / 2
        x, y = VIEWS[view](S0)
        m = y > 0.90 * H
        cx -= s * (x[m].min() + x[m].max()) / 2
        k = 2
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        im = (im * 0.55 + 255 * 0.45).astype(np.uint8)
        for V, T, c in ((S0, T0, (230, 120, 20)), (B.V, B.T, (40, 170, 40)), (A, B.T, (40, 40, 230)), (I, B.T, (0, 190, 240))):
            z = sil(V, T, view, s * k, cx * k, (y0 + 0.5) * k, im.shape[:2])
            cs, _ = cv2.findContours(z, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, c, 2, cv2.LINE_AA)
        ims.append(
            im[
                int(ys.min() * k) - 30 : int(ys.max() * k) + 30,
                (int(cx * k) - 560 if view != 'left_side' else int(cx * k) - 330) : (
                    int(cx * k) + 560 if view != 'left_side' else int(cx * k) + 330
                ),
            ]
        )
    cv2.imwrite(out, np.concatenate(ims, 1))
    arm = np.array([n.startswith(('upperarm', 'lowerarm', 'hand')) or n.split('_')[0] in FIN for n in names])
    ia = W[:, arm].sum(1) > 0.5
    tr = B.T[~ia[B.T].any(1)]
    cen = np.abs(S0[T0][:, :, 0]).max(1) < 0.215
    print('trunk and legs, width / depth in cm')
    print('height   source mesh    our T-pose     A-pose')
    for y in (1.56, 1.53, 1.50, 1.46, 1.42, 1.38, 1.34, 1.30, 1.26, 1.20, 1.14, 1.08, 1.02, 0.96, 0.90, 0.80, 0.60, 0.40):
        f = lambda V, T: (lambda p: f'{np.ptp(p[:, 0]) * 100:5.1f} /{np.ptp(p[:, 2]) * 100:5.1f}' if len(p) > 3 else '   -')(
            section(V, T, np.array([0, y, 0]), np.array([0, 1.0, 0]))
        )
        print(f'{y:.2f}  ', f(S0, T0[cen]), ' ', f(B.V, tr), ' ', f(A, tr))
    print('left arm, thickness seen from the front / from above, cm')
    at = B.T[(B.V[B.T][:, :, 0] > 0.10).all(1) & (B.V[B.T][:, :, 1] > 1.25).all(1)]
    for s in (-0.04, -0.02, 0, 0.02, 0.04, 0.07, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30, 0.36, 0.42, 0.46):
        row = []
        for V, j in ((B.V, J0), (A, r.j)):
            a, e, w = j['upperarm_l'], j['lowerarm_l'], j['hand_l']
            L = np.linalg.norm(e - a)
            u, v = unit(e - a), unit(w - e)
            p, n = (a + u * s, u) if s < L else (e + v * (s - L), v)
            c = section(V, at, p, n)
            side = np.cross(n, [0, 0, 1.0])
            side /= np.linalg.norm(side)
            c = c[np.linalg.norm(c - p, axis=1) < 0.13]
            row.append(f'{np.ptp((c - p) @ side) * 100:5.1f} /{np.ptp(c[:, 2]) * 100:5.1f}' if len(c) > 3 else '    -')
        print(f'{s * 100:4.0f}   ', *row, sep='    ')


if __name__ == '__main__':
    main(*sys.argv[1:3])
