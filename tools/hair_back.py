"""How far bodies, suits and jackets reach behind and in front, for hair that hangs down to the seat.
hair_back.py female: measures the finished models in out/ and writes pilots/female/back.json. Run it again after a new suit or jacket."""

import sys, os, json, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project

X, Y = np.arange(0, 0.29, 0.02), np.arange(1.62, 0.83, -0.02)
LIMB = 'arm', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky'


def worn(b, style):
    """The models of this body with a hairstyle, each outfit alone and under every jacket that the game puts over it. A suit that exists for under a jacket takes those of the undersuit."""
    cut = {}
    for j, p, _ in project.jackets():
        cut.setdefault(p, []).append(f'out/{p}_jacket_{j}.glb')
    out = []
    for p in project.pilots(b):
        f = f'out/{p}_{style}.glb'
        if os.path.exists(f):
            over = cut.get(p) or ('under_jacket' in project.outfit(p) and cut.get(f'{b}_undersuit')) or []
            out += [[f]] + [[f, j] for j in over if os.path.exists(j)]
    return out


def reach(b):
    """The worst of all outfits, alone and with each jacket, both sides together: z of the back and of the front at each place of the grid."""
    from tools.gamelook import Look, library, posed

    ual = library()
    back, front = np.full((len(Y), len(X)), np.nan), np.full((len(Y), len(X)), np.nan)
    for w in ('bob', 'sidepart'):
        for look in worn(b, w):
            looks = [Look(x) for x in look]
            limb = np.array([any(k in n.lower() for k in LIMB) for n in looks[0].bones])
            for p, P, _ in posed(looks, 'rest', 0, ual, b == 'male'):
                if p.name.startswith('hair') or p.name == 'crown':
                    continue
                P = P[(p.W * limb[p.J]).sum(1) < 0.5]
                i, j = np.round((Y[0] - P[:, 1]) / 0.02).astype(int), np.round(np.abs(P[:, 0]) / 0.02).astype(int)
                k = (i >= 0) & (i < len(Y)) & (j < len(X))
                for g, pick in ((back, np.fmin), (front, np.fmax)):
                    pick.at(g, (i[k], j[k]), P[k, 2])
            print(' + '.join(os.path.basename(x)[:-4] for x in look))
    return back, front


def hull(b):
    """(back, front) of pilots/<body>/back.json as functions of x and y, without holes."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import distance_transform_edt

    d = json.load(open(f'{project.ROOT}/pilots/{b}/back.json'))
    out = []
    for k in ('back', 'front'):
        g = np.array([[np.nan if v is None else v / 1000 for v in r] for r in d[k]])
        g = g[tuple(distance_transform_edt(np.isnan(g), return_distances=False, return_indices=True))]
        f = RegularGridInterpolator((-Y, X), g, bounds_error=False, fill_value=None)
        out.append(lambda x, y, f=f: f(np.c_[np.clip(-y, -Y[0], -Y[-1]), np.clip(np.abs(x), 0, X[-1])]))
    return out


if __name__ == '__main__':
    b = sys.argv[1]
    rows = lambda g: ',\n'.join('  ' + json.dumps([None if np.isnan(v) else round(v * 1000) for v in r]) for r in g)
    back, front = reach(b)
    open(f'pilots/{b}/back.json', 'w').write(f'{{\n "back": [\n{rows(back)}\n ],\n "front": [\n{rows(front)}\n ]\n}}\n')
