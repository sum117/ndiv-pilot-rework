"""Adds this pilot's face and head measures to the game's own fitting tables, so glasses and hats land on her.
The tables (source/game_data, from the game's public repository) pick the entry with the longest matching file prefix,
so one entry per hairstyle file leaves every other pilot as it was."""

import sys, json, os, glob, shutil, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.rig import *
from tools.export_glb import hair_piece
from tools import project

OUT = 'work/data/assets/wardrobe/'
GAP = 0.004


def measure(name, hair):
    d = np.load(f'work/body/{name}_texels.npz')
    on = d['on']
    m = cv2.imread(f'work/look/iris_{name}.png', 0)[on] > 127
    I = d['pos'][m]
    r = PilotRig(name)
    V, W = weights(name, r)
    H = V[W[:, r.names.index('Head')] > 0.5]
    el, er = I[I[:, 0] > 0].mean(0), I[I[:, 0] < 0].mean(0)
    ey, ez = (el[1] + er[1]) / 2, (el[2] + er[2]) / 2
    front = float(I[:, 2].max())
    band = H[(H[:, 1] > ey - 0.05) & (H[:, 1] < ey - 0.005) & (H[:, 2] > ez - 0.16) & (H[:, 2] < ez - 0.04)]
    L, Rr = band[band[:, 0].argmax()], band[band[:, 0].argmin()]
    f = lambda v: [float(x) for x in v]
    head = f(r.j['Head'])
    face = {
        'eye_l': f(el),
        'eye_r': f(er),
        'eye_front': front,
        'bridge': [0.0, float(ey), front],
        'ear_l': f(L),
        'ear_r': f(Rr),
        'head': head,
        'iris_verts': int(m.sum()),
    }
    P = hair_piece(hair, True)['P'] + r.j['Head'] - np.load(f'work/hair/{hair}.npz')['head']
    c = project.body(name)['hat']
    crown = P[P[:, 1] > c['rim_y']]
    lo, hi = crown.min(0) - GAP, crown.max(0) + GAP
    size = hi - lo
    ref = json.load(open('source/game_data/hat_bases.json'))[c['like']]
    k = (size[0] / ref['size'][0] + size[2] / ref['size'][2]) / 2 * c['ease']
    # the seat keeps its place on the head: the reference's brow point goes to this brow
    ctr = np.array(
        [0, c['brow_y'] - k * (ref['front'][1] - ref['centre'][1]), hi[2] + c['forward'] - k * (ref['front'][2] - ref['centre'][2])]
    )
    hat = {
        'head': head,
        'centre': f(ctr),
        'size': [ref['size'][0] * k, float(size[1]), ref['size'][2] * k],
        'front': [0.0, c['brow_y'], float(hi[2])],
        'back': [0.0, c['rim_y'], float(lo[2])],
    }
    print(
        name,
        'glasses at',
        np.round(face['bridge'], 3),
        'ears',
        round(L[0] - Rr[0], 3),
        'hat scale',
        round(float(k), 3),
        'centre',
        np.round(ctr, 3),
    )
    return face, hat


if __name__ == '__main__':
    F, H = [json.load(open(f'source/game_data/{n}.json')) for n in ('face_points', 'hat_bases')]
    shown = project.redressed()
    worn = {}
    for b in project.bodies():
        h = project.body(b)['hair']
        for p in project.pilots(b) if h.get('cap') else []:
            own = [pre + k for pre in project.outfit(p)['game'].get('prefixes', []) for k in (*h['styles'], 'cap')]
            if not own and not project.prefixes(p):
                continue  # (the game puts no hats and glasses on the named characters)
            worn[p] = f, q = measure(p, f'{b}_hair_{h["cap"]}')
            F |= dict.fromkeys(own, f)
            H |= dict.fromkeys(own, q)
    files = [('', F, H)]
    for i in dict.fromkeys(s[0] for s in shown):
        files += [(f'options/{i}/', *(d | {n: worn[p][k] for j, n, _, p in shown if j == i} for k, d in enumerate((F, H))))]
    for f in glob.glob('work/data/options/*/assets'):
        shutil.rmtree(f)
    for at, F, H in files:
        for p, d in (('hats/base/hat_bases.json', H), ('eyes/face_points.json', F)):
            p = 'work/data/' + at + OUT.removeprefix('work/data/') + p
            os.makedirs(os.path.dirname(p), exist_ok=True)
            json.dump(d, open(p, 'w'), indent=1)
