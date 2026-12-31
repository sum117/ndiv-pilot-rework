"""Sheet of game clips on the painted body. poses.py casual out.png "Clip@time,yaw[,pitch,cx,cy,cz,span][,Grip_x]" ..."""

import sys, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.raster import Body, shoot
from tools.rig import *
from concurrent.futures import ProcessPoolExecutor


def one(a):
    n, spec = a
    b = Body(n)
    r = PilotRig(n)
    V, W = weights(n, r)
    f = spec.split(',')
    clip, t = f[0].split('@')
    g = [x for x in f if x.startswith('Grip')]
    f = [x for x in f[1:] if not x.startswith('Grip')]
    u = r.ual
    if clip == 'rest':
        q, T = {}, {}
    else:
        Q, TT = u.pose(clip, float(t))
        q = {k: Q[u.idx[k]] for k in r.names}
        T = {'pelvis': TT[u.idx['pelvis']]}
    if g:
        q.update(r.grips()[g[0]])
    P = skin(V, W, r, r.world(q, T))
    tex = cv2.imread(f'work/look/atlas_{n}.png')[..., ::-1]
    v = [float(x) for x in f]
    v += [0, 10, 0, 0.9, 0, 2.0][len(v) :]
    fn = np.cross(P[b.T[:, 1]] - P[b.T[:, 0]], P[b.T[:, 2]] - P[b.T[:, 0]])
    vn = np.zeros_like(P)
    np.add.at(vn, b.T.ravel(), np.repeat(fn, 3, 0))
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    return shoot(P, b.T, b.UV, vn, tex, v[0], v[1], tuple(v[2:5]), v[5], (520, 680))


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as ex:
        r = list(ex.map(one, [(sys.argv[1], s) for s in sys.argv[3:]]))
    c = int(np.ceil(len(r) / (2 if len(r) > 6 else 1)))
    r += [np.full_like(r[0], 222)] * (-len(r) % c)
    cv2.imwrite(sys.argv[2], np.vstack([np.hstack(r[k : k + c]) for k in range(0, len(r), c)])[..., ::-1])
