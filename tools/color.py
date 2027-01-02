"""Turns projected texels into the final atlas. color.py female_casual
All outfit rules come from paint.json and all head measures from face.json. A rule that is not there does not run."""

import glob, sys, json, numpy as np, cv2
from scipy import ndimage
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.viewmap import nearest_fill
from tools import project, face, marks


def tones(p, L):
    s = p['steps']
    o = np.repeat(np.array(s[0][1], float)[None], len(L), 0)
    for (t0, c0), (t1, c1) in zip(s, s[1:]):
        k = np.clip((L - t1) / p['soft'] + 0.5, 0, 1)[:, None]
        k = k * k * (3 - 2 * k)
        o = o + (np.array(c1, float) - np.array(c0, float)) * k
    return o


def smooth01(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def build(name):
    P = project.paint(name)
    O = project.outfit(name)
    dz = O['head_dz']
    H = project.face(name)['head']
    ramps = list(P['ramps'])
    R_ = ramps.index
    d = np.load(f'work/body/{name}_texels.npz', allow_pickle=True)
    on = d['on']
    mat = d['mat'].copy()
    L = d['L'].copy()
    lab = d['lab'].astype(str)
    pos = d['pos']
    n = d['nrm']
    hd = d['ishead']
    acc = d['acc'].copy()
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2] - np.where(hd, dz, 0)
    ax = np.abs(x)
    LIGHT = {'skin': 82.0}
    SHADE = {'skin': 54.0, 'dark': 11.0}
    inside = lambda v, r: (v > r[0]) & (v < r[1])
    # head: one clean skin tone, a cast shadow under the jaw, and only the ears keep the drawing
    e = H['ear']
    ear = hd & (ax > e['x']) & inside(y, e['y']) & inside(z, e['z'])
    mat[hd] = 0
    acc[hd] = 0
    # one band of shadow from the chin along the jaw, behind the ear and round the nape. It is drawn as curves, because the facets of a low-poly head would give it ragged edges
    edge = lambda d: smooth01(d / 0.0028 + 0.5)
    curve = lambda c, v: PchipInterpolator(c['at'], c['y'])(np.clip(v, c['at'][0], c['at'][-1]))
    q = H['shadow']
    top = curve(q['top_by_z'], z) - y
    if q.get('steep'):  # the border is as soft where the curve drops, as behind a square jaw
        top /= np.hypot(1, (curve(q['top_by_z'], z + 5e-4) - curve(q['top_by_z'], z - 5e-4)) / 1e-3)
    k = edge(top) * edge(y - curve(q['bottom_by_angle'], np.degrees(np.arctan2(ax, z - q['axis_z'])))) * (z < q['front'])
    # the inside of the ear: shapes in a box from its front to its back and from its lobe to its top, with a border as "soft" as so many 512ths of it
    w = 512
    u, v = (z - e['z'][1]) / (e['z'][0] - e['z'][1]) * w, (y - e['y'][0]) / (e['y'][1] - e['y'][0]) * w
    m = np.zeros((w, w), np.uint8)
    for h in e['hollows']:
        cv2.fillPoly(m, [np.round(face.smooth(h) * w * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    hollow = ndimage.map_coordinates(cv2.GaussianBlur(m, (0, 0), e.get('soft', 4)) / 255.0, [v, u], order=1) * (n[:, 2] > e['faces'])
    k = np.where(ear, hollow, k)[hd]
    L[hd] = LIGHT['skin'] * (1 - k) + SHADE['skin'] * k
    # a colour that a neighbouring view lays where it does not belong: [{"ramp", "boxes": [out from, out to, y from, y to], "but": true keeps the ramp in the boxes only, false takes it away there, "else": the ramp instead, "light", "under"}]
    for q in P.get('only_in', []):
        k = q['ramp']
        m = (mat == R_(k)) & ~hd & (q['but'] != np.any([(ax >= x0) & (ax < x1) & (y >= y0) & (y < y1) for x0, x1, y0, y1 in q['boxes']], 0))
        mat[m] = R_(q['else'])
        L[m] = np.minimum(L[m], 24.0) if 'light' not in q else np.where(n[m, 1] < -0.45, q['under'], q['light'])
        acc[m] = 0
    # shirt cuffs: a ring with a shaded underside
    if 'cuffs' in P:
        q = P['cuffs']
        m = ~hd & (ax >= q['x'][0]) & (ax < q['x'][1]) & (y > 1.3)
        mat[m] = R_(q['ramp'])
        acc[m] = 0
        L[m] = np.where(n[m, 1] < -0.45, q['under'], q['light'])
    # hands: the drawings only see them edge on
    q = P['hands']
    hand = np.char.startswith(lab, 'hand') & (ax > q['from'])
    mat[hand] = R_(q['ramp'])
    acc[hand] = 0
    L[hand] = LIGHT.get(q['ramp'], 20.0)
    un = ~d['seen'] & ~hd
    if 'collar' in P:
        q = P['collar']
        c = ~hd & (y > q['above']) & (ax < q['within']) & (mat == 0)
        mat[c] = R_(q['ramp'])
        L[c] = SHADE['dark']
    if 'armhole' in P:
        # the armhole is a drawn curve, not a projected edge
        q = P['armhole']
        top = ~hd & (y > q['above']) & ~hand
        xb = PchipInterpolator(q['y'], q['x'])(np.clip(y, q['y'][0], q['y'][-1]))
        inn = top & (ax < xb)
        was = mat == 0
        L[inn & (was | un)] = 20
        near = inn & (xb - ax < q.get('clean', 0)) & (y < q.get('clean_below', 9))
        L[near] = np.maximum(L[near], 20)
        mat[inn] = R_(q['inside'])
        out = top & ~inn
        mat[out] = 0
        sk = (mat == 0) & ~hd & ~hand
        L[sk] = LIGHT['skin']
    if 'arm_plain' in P:
        # the top and the underside of the arm are in no drawing: one plain tone per stretch [from x, to x, only above this brightness, brightness]
        q = P['arm_plain']
        arm = ~hd & (np.abs(n[:, 1]) > q['steep']) & (y > q['above'])
        for x0, x1, l0, l1 in q['bands']:
            L[arm & (ax >= x0) & (ax < x1) & (L > l0)] = l1
    # parts no drawing sees: brightness ranges that become one tone
    for l0, l1, v in P.get('unseen', []):
        L[un & (L > l0) & (L <= l1)] = v
    # tips of a drawn shadow that a neighbouring view does not carry on: [y, z, radius] on both sides
    for y0, z0, r0 in P.get('stray_marks', []):
        q = (ax > 0.1) & (np.hypot(y - y0, z - z0) < r0) & (mat == 1)
        L[q] = np.maximum(L[q], 19.4)
    # bright halos of a traced line: these front boxes [x0, x1, y0, y1] hold no highlight, on both sides
    for x0, x1, y0, y1 in P.get('no_highlight', []):
        q = inside(ax, (x0, x1)) & inside(y, (y0, y1)) & (z > 0) & (mat == 1)
        L[q] = np.minimum(L[q], 20.0)
    if 'inner_leg' in P:
        # no drawing looks at the inside of the legs, so the marks that reach there are smears: only the shade stays
        q = P['inner_leg']
        m = np.char.startswith(lab, 'leg') & (-n[:, 0] * np.sign(x) > 0.6) & (y < q['below']) & (mat == R_(q['ramp']))
        if 'except' in q:
            m &= ~inside(y, q['except'])
        L[m] = np.clip(L[m], *q['light'])
        if 'soft_front' in q:
            # the dark band inside the legs gives the jeans their form, but from the front it runs out of the shade at the fork and reads as a wet patch: there it gets a middle tone, and from behind it stays as drawn
            t = q['soft_front']
            m = np.char.startswith(lab, 'leg') & (mat == R_(q['ramp']))
            s = (t['middle'] - ax) / np.hypot(t['middle'] - ax, z)  # 1 on the inside of the leg, 0 in front and behind
            k = smooth01((n[:, 2] + 0.02) / 0.1 + 0.5)
            k *= smooth01((t['from'] - t['point'] * smooth01((s - 0.35) / 0.6) - y) / 0.004 + 0.5)
            k *= smooth01((-n[:, 0] * np.sign(x) - 0.05) / 0.12) * smooth01((y - t['to']) / 0.02)
            L[m] = (L + np.maximum(t['light'] - L, 0) * k)[m]
    if 'seat' in P:
        # the fold under the seat as a curve: the underside of each cheek in shade, and a line that thins out to both ends
        q = P['seat']
        of = lambda k: PchipInterpolator(q['x'], q[k])(np.clip(ax, q['x'][0], q['x'][-1]))
        c = of('y')
        m = (mat == R_(q['ramp'])) & (n[:, 2] < 0.25) & (ax < q['x'][-1])
        L[m & (y > c) & (y < c + of('shade'))] = q['tone']
        g = np.stack([-np.sign(x) * PchipInterpolator(q['x'], q['y'])(np.clip(ax, q['x'][0], q['x'][-1]), 1), np.ones(len(x)), 0 * x], 1)
        g = np.linalg.norm(g - n * (g * n).sum(1, keepdims=True), axis=1)
        k = smooth01((of('line') - np.abs(y - c) / np.maximum(g, 0.35)) / 0.002 + 0.5) * (m & (of('line') > 1e-4))
        L = L * (1 - k) + np.minimum(L, 4) * k
    if 'marks' in P:
        marks.draw(P['marks'], list(P['accents']), pos, n, lab, L, mat, acc)
    col = np.zeros((len(L), 3))
    for i, q in enumerate(P['ramps'].values()):
        m = mat == i
        col[m] = tones(q, L[m])
    for i, q in enumerate(P.get('accents', {}).values()):
        a = smooth01((acc[:, i] - 0.5) / 0.20 + 0.5)[:, None]
        col = col * (1 - a) + np.array(q['color'], float) * a
    if 'armhole' in P:
        # the arm darkens softly towards its underside, and the hem of the armhole is a line with smooth borders, as wide where the cloth runs along the cut as elsewhere
        q = P['armhole']
        k = smooth01((-n[:, 1] - 0.1) / 0.9)[:, None] * np.array(q['under_arm'])
        skin = tones(P['ramps']['skin'], np.full(1, LIGHT['skin']))
        m = (top & ~inn) | sk
        col[m] = (skin * (1 - k))[m]
        c = PchipInterpolator(q['y'], q['x'])
        g = np.stack([np.sign(x), -c(np.clip(y, q['y'][0], q['y'][-1]), 1), 0 * x], 1)
        g = np.linalg.norm(g - n * (g * n).sum(1, keepdims=True), axis=1)
        a = (top * smooth01((q['line'] - np.abs(ax - xb) / np.maximum(g, 0.12)) / 0.0012 + 0.5))[:, None]
        col = col * (1 - a) + tones(P['ramps'][q['inside']], np.full(1, 4.0)) * a
    for q in P.get(
        'mirror', []
    ):  # a place where one side of the drawing came out better: {"box": [[x, y, z], [x, y, z]] on her left side, "to": -1} paints her right side like it
        from scipy.spatial import cKDTree

        lo, hi = np.array(q['box'])
        to = q.get('to', -1)
        box = lambda p, g: ((p > lo - g) & (p < hi + g)).all(1) & ~hd
        a, b = np.nonzero(box(pos * [-to, 1, 1], 0.01))[0], np.nonzero(box(pos * [to, 1, 1], 0))[0]
        t = cKDTree(np.c_[pos[a] * [-1, 1, 1], n[a] * [-0.01, 0.01, 0.01]])
        g, i = t.query(np.c_[pos[b], n[b] * 0.01], k=4, workers=4)
        w = 1 / (g + 3e-4) ** 2
        ok = g[:, 0] < 0.02
        col[b[ok]] = ((col[a[i]] * w[..., None]).sum(1) / w.sum(1, keepdims=True))[ok]
    if 'patches' in P:
        marks.patches(P['patches'], pos, n, col)
    marks.badges(P.get('badges', []), pos, n, col, ground=True)
    if 'button' in P:
        b = P['button']
        dx, dy = x - b['at'][0], y - b['at'][1]
        r = np.hypot(dx, dy) / b['radius']
        f = (n[:, 2] > 0.3) & (r < 1.3) & ~hd
        k = lambda t: smooth01((t - r[f]) / 0.12 + 0.5)[:, None]
        c = col[f]
        c = c * (1 - k(1.12)) + np.array(b['rim'], float) * k(1.12)
        lit = smooth01(((dy - dx)[f] / b['radius'] - 0.35) / 0.15 + 0.5)[:, None]
        c = c * (1 - k(0.86)) + (np.array(b['face'], float) * (1 - lit) + np.array(b['light'], float) * lit) * k(0.86)
        col[f] = c
    w = H['face_window']
    rgb, al, iris = face.draw(name)
    f = np.where(hd & (n[:, 2] > 0.0) & (z > 0.0) & (ax < w['x']) & inside(y, w['y']))[0]
    pm, a, ir = face.sample(x[f] * 1000, y[f] * 1000 - H['origin_y'], rgb, al, iris)
    col[f] = col[f] * (1 - a[:, None]) + pm
    # nothing on a pilot shines but the armour and the lamps
    ro = np.array([P['roughness'][k] for k in ramps], float)[mat]
    if 'gloss' in P:
        q = P['gloss']
        ro = np.where((mat == R_(q['ramp'])) & (L > q['above_light']), q['roughness'], ro)
    for i, q in enumerate(P.get('accents', {}).values()):
        if 'roughness' in q:
            ro = np.where(acc[:, i] > 0.5, q['roughness'], ro)
    # red at 0.5 turns the cel look on (shaders/)
    boot = np.char.startswith(lab, 'boot')
    ro = np.where(boot, np.minimum(ro, 175), ro)
    mr = np.zeros((*on.shape, 3))
    mr[on] = np.stack([np.zeros(len(ro)), ro, np.full(len(ro), 128.0)], -1)
    (mr,) = nearest_fill(on, [mr])
    cv2.imwrite(f'work/look/mr_{name}.png', cv2.resize(mr.astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_AREA))
    img = np.zeros((*on.shape, 3))
    img[on] = col
    mask = np.zeros(on.shape, np.float32)
    t = np.zeros(len(L), np.float32)
    t[f] = ir
    mask[on] = t
    cv2.imwrite(f'work/look/iris_{name}.png', (mask * 255).round().astype(np.uint8))
    return img, on, d


if __name__ == '__main__':
    from tools.raster import Body, shoot

    name = sys.argv[1]
    img, on, d = build(name)
    (full,) = nearest_fill(on, [img])
    full = full.astype(np.uint8)
    cv2.imwrite(f'work/look/painted_{name}.png', full[..., ::-1])
    if glob.glob(f'pilots/{name.replace("_", "/drawn/", 1)}/*.jpg'):  # clothes drawn again in place
        from tools import redraw

        full = redraw.bake_pilot(redraw.Pilot(name), full)
        Q = project.paint(name).get('badges')
        if Q:
            col = full[on].astype(float)
            marks.badges(Q, d['pos'], d['nrm'], col)
            full[on] = col.clip(0, 255).astype(np.uint8)
    cv2.imwrite(f'work/look/atlas_{name}.png', full[..., ::-1])
    b = Body(name)
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(4) as ex:
        r = list(ex.map(shoot, *zip(*[(b.V, b.T, b.UV, b.vn, full, y, p) for y, p in ((0, 0), (90, 0), (180, 0), (40, 25))])))
    cv2.imwrite(f'work/look/tex_{name}.png', np.hstack(r)[..., ::-1])
