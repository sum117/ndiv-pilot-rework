"""Places the game's hand props (cigarette, cigar, can, mug) in this pilot's right hand. holds.py [sheet.png]
A can or a mug sits where the grasp closed (tools/grasp.py), a smoke between the index and the middle finger. Writes the mod's patch of data/prop_holds.json.
The released studio cannot read a saved hold (it looks for a bone called hand_hand_r; fixed in the game's source on 2026-12-30), so the bald bodies it shows get none where the game has none of its own. Take `studio_holds` out of body.json once that build is out."""

import sys, json, os, glob, shutil, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.rig import *
from tools import project
from tools.grasp import grasp, prop_scale
from tools.raster import Body, shoot


def place(r, h):
    """The prop's axes and place in the hand bone's frame, and the posed skeleton."""
    M = r.world(r.grips()['Grip_' + h['grip']])
    H = np.linalg.inv(M['hand_r'])
    q = lambda b: (H @ M[b + '_r'][:, 3])[:3]
    g = r.cfg['grasps'][h['grip']]
    turns, c, (f, l, p) = grasp(r, '_r', g)
    if c is None:
        # between the index and the middle finger, out through the back of the hand
        at = np.mean([q(b) for b in ('index_02', 'index_03', 'middle_02', 'middle_03')], 0)
        d = unit(q('index_03') - q('index_02') + q('middle_03') - q('middle_02'))
        y = np.cross(d, l)
        y = unit(y * -np.sign(y @ p) + l * h['tilt'][0] + d * h['tilt'][1])
        x = p
    else:
        at = c
        y = unit(l + f * g['lean'])
        t = np.radians(h['turn'])
        x = p * np.cos(t) + f * np.sin(
            t
        )  # (the game drinks from one side of the rim: +z of a can, -x of a mug; it has to be the side towards the wrist)
    x = unit(x - y * (x @ y))
    B = np.stack([x, y, np.cross(x, y)], 1)
    return B, at - B @ [0, h['held_at'] * prop_scale(r), 0], M


def entry(prop, file, h, B, o):  # o in real metres
    e = R.from_matrix(B).as_euler('YXZ', degrees=True)
    return {
        'anim': h['anim'],
        'hand': 'hand_r',
        'model': file,
        'pos_cm': [round(float(v) * 100, 2) for v in o],
        'pose': {},
        'prop': prop,
        'rot_deg': [round(float(e[1]), 1), round(float(e[0]), 1), round(float(e[2]), 1)],
        'saved': '2026-12-30T00:00:00',
    }


def tube(rad, y0, y1, n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.r_[
        np.c_[rad * np.cos(a), np.full(n, y0), rad * np.sin(a)],
        np.c_[rad * np.cos(a), np.full(n, y1), rad * np.sin(a)],
        [[0, y0, 0], [0, y1, 0]],
    ]
    T = []
    for i in range(n):
        j = (i + 1) % n
        T += [(i, j + n, j), (i, i + n, j + n), (2 * n, i, j), (2 * n + 1, j + n, i + n)]
    return P, np.array(T)


def picture(name, prop, h, yaws):
    b = Body(name)
    r = PilotRig(name)
    V, W = weights(name, r)
    B, o, M = place(r, h)
    P = skin(V, W, r, M)
    Hw = M['hand_r']
    tex = cv2.imread(f'work/look/atlas_{name}.png')[..., ::-1]
    tP, tT = tube(*np.array(h['shape']) * prop_scale(r))
    tP = (np.c_[tP @ B.T + o, np.ones(len(tP))] @ Hw.T)[:, :3]
    tex = tex.copy()
    tex[:8, :8] = h['color']
    Tn = np.r_[b.T, tT + len(P)]
    X = np.r_[P, tP]
    UV = np.r_[b.UV, np.full((len(tT), 3, 2), (2 / tex.shape[1], 1 - 2 / tex.shape[0]))]
    fn = np.cross(X[Tn[:, 1]] - X[Tn[:, 0]], X[Tn[:, 2]] - X[Tn[:, 0]])
    vn = np.zeros_like(X)
    np.add.at(vn, Tn.ravel(), np.repeat(fn, 3, 0))
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    c = (Hw @ [0, 0.07, 0, 1])[:3]
    near = np.linalg.norm(X[Tn].mean(1) - c, axis=1) < 0.2
    return np.hstack([shoot(X, Tn[near], UV[near], vn, tex, y, p, tuple(c), 0.3, (300, 300)) for y, p in yaws])


def held(name):
    """Every prop in this pilot's hand: {prop: (its settings, its axes, its place in the game's measure)}."""
    r = PilotRig(name)
    return {prop: (h, B, o / prop_scale(r)) for prop, h in r.cfg['holds'].items() for B, o, _ in [place(r, h)]}


if __name__ == '__main__':
    out, options = {}, {}
    every = [p for b in project.bodies() for p in project.pilots(b)]
    with ProcessPoolExecutor(6) as ex:
        placed = dict(zip(every, ex.map(held, every)))
    for name in every:
        files = [
            (out, g)
            for g, p, w, cap in project.exports()
            if p == name and not g.startswith('pilot_rework/') and (w or project.outfit(name)['game'].get('studio_holds', True))
        ] + [(options.setdefault(i, {}), g) for i, g, _, p in project.redressed() if p == name]
        for prop, (h, B, o) in placed[name].items():
            for to, f in files:
                to[f'{prop} @ {f}.glb'] = entry(prop, f + '.glb', h, B, o)
            e = entry(prop, name, h, B, o)
            print(name, prop, e['pos_cm'], e['rot_deg'])
    patch = f'patches/{project.mod()["id"]}/data/prop_holds.json'
    shutil.rmtree('work/data/patches', ignore_errors=True)
    [os.remove(f) for f in glob.glob(f'work/data/options/*/{patch}')]
    for p, d in [(patch, out)] + [(f'options/{i}/{patch}', d) for i, d in options.items()]:
        os.makedirs(os.path.dirname('work/data/' + p), exist_ok=True)
        json.dump(d, open('work/data/' + p, 'w'), indent=1)
    open('work/data/holds.done', 'w').close()
    if len(sys.argv) > 1:
        jobs = [(n, p, h, [(0, 0), (-90, 0), (90, 0), (180, 0)]) for p, h in project.body(every[0])['holds'].items() for n in every]
        with ProcessPoolExecutor(6) as ex:
            r = list(ex.map(picture, *zip(*jobs)))
        cv2.imwrite(sys.argv[1], np.vstack([np.hstack(r[i : i + len(every)]) for i in range(0, len(r), len(every))])[..., ::-1])
