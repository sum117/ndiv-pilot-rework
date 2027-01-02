"""Does long hair go into back, shoulders, seat or a jacket, standing and moving? hair_swing.py WIG [clip@phase …]
Every outfit of this body alone and with each of its jackets, as far as the models lie in out/. One line for each: the share of the hanging hair that lies more than 4 mm inside, and the deepest place."""

import sys, os, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy.spatial import cKDTree
from tools.hair_back import worn
from tools.gamelook import Look, library, posed

CLIPS = 'rest@0', 'Idle_Loop@.5', 'Walk_Loop@0', 'Walk_Loop@.5', 'Jog_Fwd_Loop@.25', 'Jog_Fwd_Loop@.6', 'Sitting_Idle_Loop@.5'
DEEP, NEAR = 0.004, 0.03


def surface(parts):
    """Points on the clothes and the skin with their normals, close together."""
    P, N = [], []
    for p, V, _ in parts:
        X = V[p.F]
        n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        for w in ([1 / 3] * 3, [0.66, 0.17, 0.17], [0.17, 0.66, 0.17], [0.17, 0.17, 0.66]):
            P.append((X * np.array(w)[None, :, None]).sum(1))
            N.append(n)
    return np.concatenate(P), np.concatenate(N)


def main(wig, *clips):
    b, style = wig.split('_hair_')
    ual = library()
    for look in worn(b, style):
        looks = [Look(x) for x in look]
        line = []
        for c in clips or CLIPS:
            clip, t = c.split('@')
            parts = posed(looks, clip, float(t), ual, b == 'male')
            hair = [(p, P) for p, P, _ in parts if p.name == 'hair_mesh'][0]
            low = hair[0].P[:, 1] < hair[0].P[:, 1].max() - 0.24
            P = hair[1][low]
            S, N = surface([q for q in parts if q[0].name not in ('hair_mesh', 'crown', 'bow')])
            d, i = cKDTree(S).query(P, workers=4)
            s = np.where(d < NEAR, ((S[i] - P) * N[i]).sum(1), 0)
            at = P[s.argmax()]
            line.append(
                f'{clip}@{t} {(s > DEEP).mean() * 100:.1f}% {s.max() * 1000:.0f}mm'
                + (f' ({at[0]:.2f} {at[1]:.2f} {at[2]:.2f})' if s.max() > DEEP else '')
            )
        print(' + '.join(os.path.basename(x)[:-4] for x in look), '|', ' | '.join(line), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
