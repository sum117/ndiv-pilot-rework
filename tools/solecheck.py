"""How far the soles are from the floor in each clip. solecheck.py casual|hardsuit|<original> library.glb ...   (- is the game's own)"""

import sys, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
import tools.armcheck as A


def one(a):
    n, lib = a
    x = A.Original(n + '.glb', A.UAL if lib == '-' else lib) if n.endswith('rigged') else A.Ours(n, A.UAL if lib == '-' else lib)
    r = []
    for c in ('Idle_Loop', 'Walk_Loop', 'Jog_Fwd_Loop'):
        L = max(k[-1] for k, _ in x.ual.clip(c).values())
        y = [
            x.posed(A.game_pose(x.ual, x.names, x.Q, c, t), A.hips(x.ual, x.hip, c, t))[0][:, 1].min() * 100
            for t in np.linspace(0, L, 16, endpoint=False)
        ]
        r.append('%s %.1f..%.1f' % (c[:5], min(y), max(y)))
    return '%-18s %-26s lowest sole, cm: ' % (n, lib[-26:]) + '   '.join(r)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as ex:
        print('\n'.join(ex.map(one, [(sys.argv[1], l) for l in sys.argv[2:]])))
