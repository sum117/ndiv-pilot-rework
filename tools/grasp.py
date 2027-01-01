"""Closes a hand round a cylinder: every finger joint bends until its segment touches, the thumb goes to the far side.
All in the hand bone's frame. Returns {bone: turn from the straight hand} and the cylinder's middle and axes."""

import hashlib, json, os, numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

FIN = ('index', 'middle', 'ring', 'pinky')
SEQ = ('01', '02', '03', '04_leaf')
unit = lambda v: v / (np.linalg.norm(v) + 1e-12)
_GRASP_MEM = {}
_SRC_HASH = hashlib.sha256(open(__file__, 'rb').read()).digest()


def frame(rig, side):
    H = rig.G0['hand' + side]
    h = rig.j0['hand' + side]
    j = lambda b: H.T @ (rig.j0[b + side] - h)
    f = unit(j('middle_02') - j('middle_01'))
    l = j('index_01') - j('pinky_01')
    l = unit(l - f * (l @ f))
    p = np.cross(l, f)
    p *= np.sign(p @ (H.T @ np.array([0, -1.0, 0])))
    return j, f, l, p


def gap(a, b, c, l):
    """Distance from segment a-b to the cylinder's axis line."""
    P = a + (b - a) * np.linspace(0.15, 1, 12)[:, None] - c
    return np.linalg.norm(P - np.outer(P @ l, l), axis=1).min()


def prop_scale(rig):
    """The game sizes every pilot by the height of the Head bone, and the props in real metres: skeleton units to one of those."""
    s = rig.cfg['game_size']
    return rig.j['Head'][1] / (s['pilot_height'] * s['head_at'])


def _grasp_key(rig, side, g):
    h = hashlib.sha256(_SRC_HASH)
    h.update(side.encode())
    h.update(json.dumps(g, sort_keys=True).encode())
    h.update(np.asarray(rig.G0['hand' + side], np.float64).tobytes())
    h.update(np.asarray(rig.j0['hand' + side], np.float64).tobytes())
    for n in FIN + ('thumb',):
        for s_ in SEQ:
            h.update(np.asarray(rig.j0[f'{n}_{s_}{side}'], np.float64).tobytes())
    h.update(np.float64(prop_scale(rig)).tobytes())
    return h.hexdigest()[:20]


def grasp(rig, side, g):
    key = _grasp_key(rig, side, g)
    hit = _GRASP_MEM.get(key)
    if hit is not None:
        return hit
    cf = f'work/cache/grasp_{key}.npz'
    if os.path.exists(cf):
        d = np.load(cf)
        out = {str(k): d['turns'][i] for i, k in enumerate(d['bones'])}
        c = None if not bool(d['has_c']) else d['c']
        res = (out, c, (d['f'], d['l'], d['p']))
        _GRASP_MEM[key] = res
        return res
    j, f, l, p = frame(rig, side)
    out = {}
    r = g['finger_radius']
    rad = g.get('radius', 0) * prop_scale(rig)
    turn = lambda a, d: R.from_rotvec(a * np.radians(d)).as_matrix()
    if 'curl' in g:
        for n in FIN:
            D = turn(p * np.sign(np.cross(p, f) @ l), g['spread'][n])
            for k in range(3):
                D = D @ turn(unit(np.cross(unit(j(f'{n}_{SEQ[k + 1]}') - j(f'{n}_{SEQ[k]}')), p)), g['curl'][n][k])
                out[f'{n}_{SEQ[k]}'] = D
        c = None
    else:
        a, b, s = g['seat']
        ax = unit(l + f * g['lean'])
        c = j('middle_01') + f * a + p * (b + rad) + l * s
        reach = rad + r
        for n in FIN:
            D = np.eye(3)
            at = j(f'{n}_01')
            for k in range(3):
                own = j(f'{n}_{SEQ[k + 1]}') - j(f'{n}_{SEQ[k]}')
                fl = unit(np.cross(own, p))
                best = 0
                for d in np.arange(0, g['bend'][k] + 0.1, 1.0):
                    if gap(at, at + D @ turn(fl, d) @ own, c, ax) < reach:
                        break
                    best = d
                D = D @ turn(fl, best)
                out[f'{n}_{SEQ[k]}'] = D
                at = at + D @ own
    own = [j(f'thumb_{SEQ[k + 1]}') - j(f'thumb_{SEQ[k]}') for k in range(3)]
    ax0 = unit(np.cross(own[0], p))
    t0 = j('thumb_01')

    def chain(x):
        D = R.from_rotvec(x[:3]).as_matrix()
        Ds = [D]
        at = [t0]
        fl = unit(np.cross(own[1], g.get('thumb_flex', 1) * (p - f)))
        for k in (1, 2):
            Ds.append(Ds[-1] @ R.from_rotvec(fl * x[2 + k]).as_matrix())
        for k in range(3):
            at.append(at[-1] + Ds[k] @ own[k])
        return Ds, at

    if c is None:
        T = np.mean([j('ring_01')] + [j('middle_01')], 0) + f * g['thumb_to'][0] + p * g['thumb_to'][1] + l * g['thumb_to'][2]
        pen = lambda at: 0
    else:
        u = unit(p * g['thumb_to'][0] + f * g['thumb_to'][1])
        T = c + u * reach + l * g['thumb_to'][2]
        pen = lambda at: sum(max(0, reach - gap(at[k], at[k + 1], c, ax)) ** 2 for k in range(3))

    def cost(x):
        Ds, at = chain(x)
        return (
            1e4 * ((at[3] - T) @ (at[3] - T))
            + 4e4 * pen(at)
            + 0.12 * (x @ x)
            + 5 * (min(0, x[3]) ** 2 + min(0, x[4]) ** 2 + max(0, x[3] - 1.0) ** 2 + max(0, x[4] - 1.1) ** 2)
        )

    x = min(
        (
            minimize(cost, x0, method='Powell', options={'maxiter': 4000})
            for x0 in (np.zeros(5), np.r_[ax0 * 0.6, 0.3, 0.3], np.r_[-ax0 * 0.6, 0.3, 0.3])
        ),
        key=lambda q: q.fun,
    ).x
    for k, D in enumerate(chain(x)[0]):
        out[f'thumb_{SEQ[k]}'] = D
    os.makedirs('work/cache', exist_ok=True)
    tmp = f'{cf}.{os.getpid()}.npz'
    bones = list(out)
    np.savez(
        tmp,
        bones=np.array(bones),
        turns=np.stack([out[k] for k in bones]),
        has_c=c is not None,
        c=np.zeros(3) if c is None else c,
        f=f,
        l=l,
        p=p,
    )
    os.replace(tmp, cf)
    res = (out, c, (f, l, p))
    _GRASP_MEM[key] = res
    return res


def rotations(rig, side, turns):
    """The turns as local bone rotations of the rig."""
    H = rig.G0['hand' + side]
    q = {}
    for n in FIN + ('thumb',):
        prev = H
        for k in range(3):
            b = f'{n}_{SEQ[k]}'
            G = H @ turns[b] @ H.T @ rig.G0[b + side]
            q[b + side] = R.from_matrix(prev.T @ G).as_quat()
            prev = G
        q[f'{n}_04_leaf{side}'] = rig.Q[f'{n}_04_leaf{side}']
    return q
