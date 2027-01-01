"""How deep the hands and forearms go into the body in the game's clips. armcheck.py [clips=library.glb] ID|<file of the game's own pilot, without .glb> ..."""

import sys, functools, numpy as np, igl

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.rig import *
from tools.gltfrig import Rig, VANILLA, acc
from tools.raster import Body
from scipy.spatial.transform import Slerp

ROOT = R.from_quat([-0.70710678, 0, 0, 0.70710678])
CLIPS = ('Idle_Loop', 'Walk_Loop', 'Jog_Fwd_Loop', 'Idle_Talking_Loop', 'Sitting_Idle_Loop')


class _CachedRig(Rig):
    clip = functools.lru_cache(None)(Rig.clip)


@functools.lru_cache(None)
def _ual(path):
    return _CachedRig(path)


def slerp(a, b, k):
    return Slerp([0, 1], R.from_quat([a, b]))(k).as_quat()


def game_pose(ual, names, rest, clip, t):
    """The clip as the game plays it: the clavicles eased 60 % to the pilot's rest, the head tipped back, the hips at her height, the fingers left alone."""
    Q, T = ual.pose(clip, t)
    q = {b: Q[ual.idx[b]] for b in names if b in ual.idx and b.split('_')[0] not in FIN}
    for s in ('_l', '_r'):
        q['clavicle' + s] = slerp(q['clavicle' + s], rest['clavicle' + s], 0.6)
    if clip in ('Idle_Loop', 'Sitting_Idle_Loop'):
        for b in ('pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'Head'):
            q[b] = slerp(q[b], rest[b], 0.6 if clip == 'Idle_Loop' else 0.5)
    if clip == 'Idle_Loop':
        for b in ('thigh', 'calf', 'foot', 'ball'):
            for s in ('_l', '_r'):
                q[b + s] = slerp(q[b + s], rest[b + s], 0.6)
    up = (
        R.from_quat(rest['pelvis'])
        * R.from_quat(rest['spine_01'])
        * R.from_quat(rest['spine_02'])
        * R.from_quat(rest['spine_03'])
        * R.from_quat(rest['neck_01'])
    )
    up = ROOT * up
    q['Head'] = (
        R.from_rotvec(up.inv().apply([1, 0, 0]) * np.radians(-25 * (0.4 if clip == 'Idle_Loop' else 1))) * R.from_quat(q['Head'])
    ).as_quat()
    return q


def hips(ual, rest_t, clip, t):
    """Her pelvis offset in the clip: the pack's own movement from its rest, put on her rest."""
    i = ual.idx['pelvis']
    d = ual.pose(clip, t)[1][i] - ual.T[i]
    return rest_t + d * (np.array([1, 0.4, 1]) if clip == 'Idle_Loop' else 1)


def depth(P, F, W, names):
    top = np.array(names, object)[W.argmax(1)]
    arm = np.array([n.startswith(('hand', 'lowerarm')) or n.split('_')[0] in FIN for n in top])
    trunk = np.array([n.startswith(('pelvis', 'spine', 'thigh')) for n in top])
    fb = F[trunk[F].all(1)]
    q = P[arm]
    near = q[:, 1] > 0.45 * P[:, 1].max()
    q = q[near]
    sd, _, _, _ = igl.signed_distance(
        np.asfortranarray(q, float),
        np.asfortranarray(P, float),
        np.asfortranarray(fb, np.int64),
        sign_type=igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL,
    )
    inside = (sd < 0) & (-sd < 0.09)
    return float((-sd[inside]).max()) if inside.any() else float(-np.abs(sd).min())


class Original:
    """The game's own pilot, read from its file."""

    def __init__(s, file='apose_web_rigged.glb', clips=UAL):
        s.v = v = Rig(VANILLA + file)
        g = v.g
        s.names = v.bones
        s.ual = _ual(clips)
        s.hip = v.T[v.idx['pelvis']]
        s.Q = {b: v.Q[v.idx[b]] for b in s.names}
        ibm = acc(g, g.skins[0].inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
        P, F, W = [], [], []
        n = 0
        for m in g.meshes:
            if m.name and 'hair' in m.name:
                continue
            for q in m.primitives:
                a = q.attributes
                p = acc(g, a.POSITION).astype(float)
                j = acc(g, a.JOINTS_0).astype(int)
                w = acc(g, a.WEIGHTS_0).astype(float)
                w /= w.sum(1, keepdims=True)
                D = np.zeros((len(p), len(s.names)))
                [np.add.at(D, (np.arange(len(p)), j[:, k]), w[:, k]) for k in range(4)]
                P.append(p)
                W.append(D)
                F.append(acc(g, q.indices).reshape(-1, 3).astype(int) + n)
                n += len(p)
        s.P, s.F, s.W, s.ibm = np.concatenate(P), np.concatenate(F), np.concatenate(W), ibm

    def posed(s, q, T):
        v = s.v
        Q, TT = v.Q.copy(), v.T.copy()
        for b, x in q.items():
            Q[v.idx[b]] = x
        if T is not None:
            TT[v.idx['pelvis']] = T
        M = v.fk(Q, TT)
        A = np.stack([M[v.idx[b]] @ s.ibm[k] for k, b in enumerate(s.names)])
        return np.einsum('ij,jkl,il->ik', s.W, A[:, :3], np.c_[s.P, np.ones(len(s.P))]), {b: M[v.idx[b]][:3, 3] for b in s.names}


class Ours:
    def __init__(s, name, clips=UAL):
        s.r = PilotRig(name)
        s.V, s.W = weights(name, s.r)
        s.F = Body(name).T
        s.names = s.r.names
        s.ual = _ual(clips)
        s.Q = s.r.Q
        s.hip = s.r.T['pelvis']

    def posed(s, q, T):
        M = s.r.world(q, None if T is None else {'pelvis': T})
        return skin(s.V, s.W, s.r, M), {b: M[b][:3, 3] for b in s.names}


def run(n, lib=UAL, clips=CLIPS, frames=12):
    o = Original(n + '.glb', lib) if n.endswith('rigged') else Ours(n, lib)
    out = []
    for c in clips:
        L = max(k[-1] for k, _ in o.ual.clip(c).values())
        r = []
        for t in np.linspace(0, L, frames, endpoint=False):
            P, j = o.posed(game_pose(o.ual, o.names, o.Q, c, t), hips(o.ual, o.hip, c, t))
            H = P[:, 1].max() - P[:, 1].min() if c != 'Sitting_Idle_Loop' else 1.838
            ang = [
                np.degrees(np.arctan2(s * (j['hand' + e][0] - j['upperarm' + e][0]), j['upperarm' + e][1] - j['hand' + e][1]))
                for e, s in (('_l', 1), ('_r', -1))
            ]
            r.append((depth(P, o.F, o.W, o.names) * 100, *ang, s_width(j)))
        r = np.array(r)
        out.append(
            '%-18s deepest %5.1f cm  frames inside %2d/12  arm angle out %5.1f (least %5.1f)'
            % (c, r[:, 0].max(), (r[:, 0] > 0.3).sum(), r[:, 1:3].mean(), r[:, 1:3].min())
        )
    return n + '\n  ' + '\n  '.join(out)


def s_width(j):
    return abs(j['upperarm_l'][0] - j['upperarm_r'][0])


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor

    lib = next((a[6:] for a in sys.argv if a.startswith('clips=')), UAL)
    names = [a for a in sys.argv[1:] if '=' not in a]
    _ual(lib)
    if len(names) <= 1:
        print('\n'.join(run(n, lib) for n in names))
    else:
        with ProcessPoolExecutor(min(4, len(names))) as ex:
            print('\n'.join(ex.map(run, names, [lib] * len(names))))
