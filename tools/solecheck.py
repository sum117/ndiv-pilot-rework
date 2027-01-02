"""How far the soles are from the floor in each clip. solecheck.py casual|hardsuit|<original> library.glb ...   (- is the game's own)"""

import sys, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
import tools.armcheck as A

_PILOT = {}


def _pilot(n, lib):
    if n not in _PILOT:
        _PILOT[n] = A.Original(n + '.glb', lib) if n.endswith('rigged') else A.Ours(n, lib)
    return _PILOT[n]


def one(a):
    n, lib = a
    ual = A._ual(A.UAL if lib == '-' else lib)
    x = _pilot(n, A.UAL if lib == '-' else lib)
    r = []
    for c in ('Idle_Loop', 'Walk_Loop', 'Jog_Fwd_Loop'):
        L = max(k[-1] for k, _ in ual.clip(c).values())
        y = [
            x.posed(A.game_pose(ual, x.names, x.Q, c, t), A.hips(ual, x.hip, c, t))[0][:, 1].min() * 100
            for t in np.linspace(0, L, 16, endpoint=False)
        ]
        r.append('%s %.1f..%.1f' % (c[:5], min(y), max(y)))
    return '%-18s %-26s lowest sole, cm: ' % (n, lib[-26:]) + '   '.join(r)


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(sys.argv[1], l) for l in sys.argv[2:]]
    if len(jobs) <= 1:
        print('\n'.join(one(j) for j in jobs))
    else:
        _pilot(sys.argv[1], A.UAL if jobs[0][1] == '-' else jobs[0][1])
        with ProcessPoolExecutor(min(4, len(jobs))) as ex:
            print('\n'.join(ex.map(one, jobs)))
