"""Keeps the volume of a bent joint. Plain skinning mixes two bone poses in a straight line, so an elbow bent by 90 degrees gets 30 % thinner and a knee in a run half.
Each hinge gets two helper bones. They sit on the two real bones and never move against them, but their bind matrices shear the joint along the limb, one forwards and one back.
At rest the two shears cancel to nothing. When the joint bends they turn against each other, and what is left pushes the outer side out and the inner side in, by k sin(angle/2): almost exactly what the mixing takes away."""

import numpy as np

unit = lambda v: v / (np.linalg.norm(v) + 1e-12)
HINGES = {'elbow': ('upperarm', 'lowerarm', 'hand'), 'knee': ('thigh', 'calf', 'foot'), 'hip': ('pelvis', 'thigh', 'calf')}


def hinge(rig, kind, side):
    """Middle, direction of the limb and the side it bends to, in the rest pose."""
    a, b, c = (n if n == 'pelvis' else n + side for n in HINGES[kind])
    j = rig.j
    x = unit(unit(j[c] - j[b]) + (unit(j[b] - j[a]) if a != 'pelvis' else 0))
    f = {'elbow': bend(rig, side), 'knee': np.array([0, 0, -1.0]), 'hip': np.array([0, 0, 1.0])}[kind]
    return a, b, j[b], x, unit(f - x * (f @ x))


def bend(rig, side):
    """The side the forearm bends to: read from the clips, as the turn of the forearm against the upper arm."""
    from tools.rig import ual_pose

    rest = rig.world()
    u, l = 'upperarm' + side, 'lowerarm' + side
    inv_u = np.linalg.inv(rest[u])
    inv_l = np.linalg.inv(rest[l])
    x = unit(rig.j['hand' + side] - rig.j[l])
    s = np.zeros(3)
    for clip in ('Jog_Fwd_Loop', 'Walk_Loop', 'Sitting_Idle_Loop', 'Idle_Loop'):
        for t in (0, 0.15, 0.3, 0.45, 0.6):
            M = ual_pose(rig, clip, t)
            Gu = (M[u] @ inv_u)[:3, :3]
            Gl = (M[l] @ inv_l)[:3, :3]
            s += (Gu.T @ Gl) @ x - x
    return s


def helpers(rig, V, W):
    """W with the columns of the helper bones, their names, the real bone each sits on, and the shear of each (4x4, rest space)."""
    cfg = rig.cfg.get('joint_volume', {'elbow': 0.55, 'knee': 0.55, 'hip': 0.3})
    names = list(rig.names)
    ix = {n: i for i, n in enumerate(names)}
    W = W / W.sum(1, keepdims=True)
    extra = []
    for kind, k in cfg.items():
        for side in ('_l', '_r'):
            a, b, c, x, f = hinge(rig, kind, side)
            m = np.minimum(W[:, ix[a]], W[:, ix[b]])
            m = np.where((m > 0.02) & (W[:, len(ix) :].sum(1) == 0), m, 0)
            many = (m > 0) & ((W > 0).sum(1) > 3)
            if many.any():  # four bones a point at most: here the smallest of the others go
                q = W[many]
                o = q.copy()
                o[:, [ix[a], ix[b]]] = 0
                top = o.argmax(1)
                r = np.arange(len(q))
                keep = np.zeros_like(q)
                keep[:, ix[a]], keep[:, ix[b]] = q[:, ix[a]], q[:, ix[b]]
                keep[r, top] = o[r, top]
                W[many] = keep / keep.sum(1, keepdims=True)
                m = np.where(m > 0, np.minimum(W[:, ix[a]], W[:, ix[b]]), 0)
            W[:, ix[a]] -= m
            W[:, ix[b]] -= m
            for n, s in ((a, -1), (b, 1)):
                S = np.eye(4)
                S[:3, :3] += s * k * np.outer(x, f)
                S[:3, 3] = -s * k * x * (c @ f)
                extra.append((f'{n if n == "pelvis" else n[:-2]}_{kind}{side}', n, S))
                W = np.c_[W, m]
    return W, names + [e[0] for e in extra], dict((e[0], e[1]) for e in extra), dict((e[0], e[2]) for e in extra)


def posed(M, on):
    return {**M, **{h: M[b] for h, b in on.items()}}


if __name__ == '__main__':
    import sys

    sys.path.insert(0, __file__.rsplit('/', 2)[0])
    from tools.rig import *
    from tools.raster import Body

    for id in sys.argv[1:]:
        r = PilotRig(id)
        V, W = weights(id, r)
        W2, names, on, S = helpers(r, V, W)
        rest = posed(r.world(), on)
        print(id, 'bones a point', (W2 > 0).sum(1).max(), 'sum', np.ptp(W2.sum(1)))

        def pose(M, W, ns, S):
            A = np.stack([M[n] @ np.linalg.inv(rest[n]) @ S.get(n, np.eye(4)) for n in ns])
            return np.einsum('ij,jkl,il->ik', W, A[:, :3], np.c_[V, np.ones(len(V))])

        print(' rest moves by', np.abs(pose(rest, W2, names, S) - V).max())
        F = Body(id).T
        cone = lambda P, T, c: np.einsum('ij,ij->', P[T[:, 0]] - c, np.cross(P[T[:, 1]] - c, P[T[:, 2]] - c)) / 6
        for clip, ts in (('Jog_Fwd_Loop', np.linspace(0, 0.7, 8)), ('Sitting_Idle_Loop', [0.0])):
            for kind in HINGES:
                out = []
                for t in ts:
                    M = posed(ual_pose(r, clip, t), on)
                    A, B = pose(M, W, r.names, {}), pose(M, W2, names, S)
                    for side in ('_l', '_r'):
                        a, b, c, x, f = hinge(r, kind, side)
                        T = F[(np.linalg.norm(V[F].mean(1) - c, axis=1) < 0.10) & (V[F].mean(1)[:, 0] * (1 if side == '_l' else -1) > 0.0)]
                        c2 = (M[b] @ np.linalg.inv(rest[b]) @ np.r_[c, 1])[:3]
                        v = cone(V, T, c)
                        G = lambda n: (M[n] @ np.linalg.inv(rest[n]))[:3, :3]
                        ang = np.degrees(np.arccos(np.clip((G(a) @ x) @ (G(b) @ x), -1, 1)))
                        out.append((cone(A, T, c2) / v, cone(B, T, c2) / v, ang))
                o = np.array(out)
                i = o[:, 0].argmin()
                print(
                    f'  {clip:18s} {kind:6s} thinnest: before %.2f, after %.2f (bent %d degrees)   fullest after %.2f'
                    % (o[i, 0], o[i, 1], o[i, 2], o[:, 1].max())
                )
