"""Does the pilot show through a jacket? Counts pixels of the pilot that lie inside the jacket's cloth, over walk, jog, idle, sitting and loitering, from eight sides.
sleevecheck.py pilot.glb jacket.glb ...      the worst views go to work/cache/sleeve_<jacket>.png"""

import sys, os, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.gamelook import *
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor

CLIPS = {
    'Idle_Loop': (0.5, 2.0),
    'Walk_Loop': (0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9),
    'Jog_Fwd_Loop': (0, 0.09, 0.18, 0.27, 0.36, 0.45, 0.54, 0.63),
    'Sitting_Idle_Loop': (0.5,),
    'Idle_Talking_Loop': (0.6, 1.4, 2.2),
}
MORE = {
    'out/UAL2.glb': {'Idle_TalkingPhone_Loop': (1.0,), 'Idle_Rail_Loop': (1.0,), 'Idle_Rail_Call': (1.0,), 'Idle_FoldArms_Loop': (1.0,)}
}


_SHARED = {}


def _prep(pilot):
    if pilot not in _SHARED:
        ual = library(os.environ.get('UAL'))
        lib = {c: ual for c in CLIPS}
        clips = dict(CLIPS)
        for f, m in MORE.items():
            u = library(f'{ROOT}/{f}')
            clips.update(m)
            lib.update({c: u for c in m})
        base = Look(pilot)
        male = 'male' in os.path.basename(pilot).split('_')
        hands = [
            np.isin(
                p.J[np.arange(len(p.J)), p.W.argmax(1)],
                [
                    i
                    for i, n in enumerate(base.bones)
                    if n.startswith(('hand', 'lowerarm', 'Head', 'neck', 'index', 'middle', 'ring', 'pinky', 'thumb'))
                ],
            )
            for p in base.parts
        ]
        for h, (p, X, _) in zip(hands, posed([base], 'rest', 0, ual, male, False)):
            h |= (X[:, 2] > 0) & (np.abs(X[:, 0]) < 0.12) | (
                X[:, 1] < 1.12
            )  # the shirt in the open front and the hips under the hem are meant to be seen
        for p in base.parts:
            if not p.name.startswith('hair'):
                p.P = tuck(p.P, male, False)
        _SHARED[pilot] = (base, male, hands, clips, lib)
    return _SHARED[pilot]


def one(a):
    pilot, j = a
    base, male, hands, clips, lib = _prep(pilot)
    jk = Look(j)
    for p in jk.parts:
        if not p.name.startswith('hair'):
            p.P = tuck(p.P, male, True)
    L = [base, jk]
    n0 = len(L[0].parts)
    R = []
    for c, ts in clips.items():
        for t in ts:
            P = posed(L, c, t, lib[c], male, tucked=False)
            for y in range(0, 360, 45):
                who, tri = shoot(P, y, 4, (0, 1.2, 0), 1.0, (300, 300), ss=1, ids=True)
                cloth = who >= n0
                skin = np.zeros(who.shape, bool)
                for i, p in enumerate(L[0].parts):
                    m = who == i
                    skin[m] = ~hands[i][p.F[tri[m], 0]]
                lab, n = nd.label(skin)  # an island of pilot that touches nothing but cloth
                if n:
                    s = 0
                    for k, sl in enumerate(nd.find_objects(lab), 1):
                        g = tuple(slice(max(q.start - 2, 0), q.stop + 2) for q in sl)
                        m = lab[g] == k
                        ring = nd.binary_dilation(m, iterations=1) & ~m
                        c_ = cloth[g][ring].mean() if ring.any() else 0
                        s += m.sum() if c_ > 0.97 and m.sum() < 2500 else 0
                    if s:
                        R.append((int(s), c, t, y))
    R.sort(reverse=True)
    k = [shoot(posed(L, c, t, lib[c], male, tucked=False), y, 4, (0, 1.2, 0), 1.0, (420, 420)) for _, c, t, y in R[:4]]
    if k:
        cv2.imwrite(f'{ROOT}/work/cache/sleeve_{os.path.basename(j)[:-4]}.png', np.hstack(k)[..., ::-1])
    return os.path.basename(j), sum(r[0] for r in R), R[:3]


if __name__ == '__main__':
    pilot, jackets = sys.argv[1], sys.argv[2:]
    _prep(pilot)
    jobs = [(pilot, j) for j in jackets]
    if len(jobs) <= 1:
        for n, s, r in (one(job) for job in jobs):
            print(n, 'pixels', s, r)
    else:
        with ProcessPoolExecutor(min(6, len(jobs))) as ex:
            for n, s, r in ex.map(one, jobs):
                print(n, 'pixels', s, r)
