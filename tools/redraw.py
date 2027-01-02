"""Draws the surface of a finished jacket again, in place. The jacket is rendered flat from known cameras, an image model redraws only its surface, and each picture goes back onto the atlas through the same camera, so no line is ever stretched.
redraw.py views  female bomber ...     the renders to draw over, in work/redraw/jackets/<body>_<style>/<view>.png
redraw.py draw   female bomber[:left,right] ...     has the missing ones, or the named ones, redrawn (by your own image model, NDIV_DRAW) into pilots/<body>/drawn/jacket_<style>/<view>.jpg
redraw.py bake   female bomber ...     the drawn atlas that jacket.py puts on the jacket: work/look/jacket_<body>_<style>.png
redraw.py look   female bomber ...     the baked jacket from eight sides, in work/redraw/jackets/<body>_<style>/look.png
redraw.py pilot  female_uniform[:left,right] ...      the same for the clothes of an outfit from the hips up: pilots/<body>/drawn/<outfit>/<view>.jpg, sheet in work/redraw/bodies/<pilot>/look.png
redraw.py ask    female_uniform     without an image model at hand: writes each picture to draw over and its words to work/redraw/bodies/<pilot>/ask/
redraw.py take   female_uniform:front new.png ...     takes the picture that came back: measured, aligned and put into pilots/<body>/drawn/<outfit>/
The pictures belong to the shape: after a change of the cut, views and draw have to run again for that jacket. build.py bakes the pictures as soon as they are there. The jackets over the undersuit share the atlas of the casual ones."""

import sys, os, json, hashlib, subprocess, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy import ndimage as nd
from tools import project
from tools.gamelook import raster, camera

ROOT = project.ROOT
SIZE = 2048
VIEWS = {
    'front': dict(yaw=0, pitch=8, c=(0, 1.285, 0), px=(1200, 896), span=0.68, ratio='4:3'),
    'back': dict(yaw=180, pitch=8, c=(0, 1.285, 0), px=(1200, 896), span=0.68, ratio='4:3'),
    'left': dict(yaw=90, pitch=16, c=(0, 1.285, -0.02), px=(896, 1200), span=0.68, ratio='3:4'),
    'right': dict(yaw=270, pitch=16, c=(0, 1.285, -0.02), px=(896, 1200), span=0.68, ratio='3:4'),
}
S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def pixels(P, v):
    q = VIEWS[v]
    w, h = q['px']
    r, u, f = camera(q['yaw'], q['pitch'])
    k = h / q['span']
    X = P - np.array(q['c'])
    return np.stack([w / 2 + k * (X @ r), h / 2 - k * (X @ u), X @ f], -1), f


def folder(b, st):
    d = f'{ROOT}/work/redraw/jackets/{b}_{st}'
    os.makedirs(d, exist_ok=True)
    return d


def drawn(b, st):
    return f'{ROOT}/pilots/{b}/drawn/jacket_{st}'


def flat(J, alb, v, ss=2):
    """The jacket on its wearer in plain colours, as the picture to draw over."""
    w = J.w
    q = VIEWS[v]
    W, H = [ss * k for k in q['px']]
    V = np.r_[w.V, J.V]
    T = np.r_[w.T, J.T + len(w.V)]
    n = len(w.T)
    X, _ = pixels(V, v)
    I, B, _ = raster(X[T] * [ss, ss, 1], W, H)
    body = cv2.imread(f'{ROOT}/work/look/atlas_{w.id}.png')[..., ::-1]
    out = np.full((H, W, 3), 222.0)
    uvb = w.UV
    for m, tex, uv in (((I >= 0) & (I < n), body, uvb), (I >= n, alb, J.UV[J.T] * [1, -1] + [0, 1])):
        i = I[m] - (0 if tex is body else n)
        p = (uv[i] * B[m][:, :, None]).sum(1)
        out[m] = np.stack(
            [
                nd.map_coordinates(
                    tex[:, :, k].astype(np.float32), [p[:, 1] * tex.shape[0] - 0.5, p[:, 0] * tex.shape[1] - 0.5], order=1, mode='nearest'
                )
                for k in range(3)
            ],
            1,
        )
    return cv2.resize(out.astype(np.float32), q['px'], interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)


def clean_edge(J, pic, v):
    """The older painting has a strip of the shirt on the cloth beside an open front. The picture to draw over goes without it, or it would be drawn again."""
    w = J.w
    W, H = VIEWS[v]['px']
    V = np.r_[w.V, J.V]
    T = np.r_[w.T, J.T + len(w.V)]
    n = len(w.T)
    X, _ = pixels(V, v)
    I, _, _ = raster(X[T], W, H)
    body = (I >= 0) & (I < n)
    own = np.where(I >= n, I - n, 0)
    mine = (I >= n) & (J.part[own] == 'trunk')
    c = pic.astype(float)
    near = nd.distance_transform_edt(~body) < 30
    q = mine & near
    mid = np.median(c[mine & ~near], 0)
    shirt = np.median(c[body & (nd.distance_transform_edt(~mine) < 30)], 0)
    bad = q & (np.linalg.norm(c - shirt, axis=2) < np.linalg.norm(c - mid, axis=2))
    bad = nd.binary_dilation(bad, iterations=2) & mine
    out = pic.copy()
    out[bad] = mid
    return out


def align(base, new):
    """The picture that came back may sit a pixel or two off. The outline of the render says where it belongs."""
    h, w = base.shape[:2]
    new = cv2.resize(new, (w, h), interpolation=cv2.INTER_AREA) if new.shape[:2] != (h, w) else new
    g = lambda a: cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
    try:
        cc, M = cv2.findTransformECC(
            g(base),
            g(new),
            np.eye(2, 3, dtype=np.float32),
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-5),
            None,
            5,
        )
    except cv2.error:
        return new, 0.0, 0.0
    c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float)
    off = np.abs(c @ M.T - c[:, :2]).max()
    return (
        (
            cv2.warpAffine(new, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            if off < 24
            else new
        ),
        cc,
        off,
    )


def over_border(im, mine, part):
    """Where a drawn collar or sleeve is a little larger than the real one, its colour lies on the cloth beside it. Those pixels do not count."""
    bad = np.zeros(mine.shape, bool)
    kinds = [mine & (np.char.find(part.astype(str), k) == 0) for k in ('trunk', 'sleeve', 'collar')]
    mid = [np.median(im[k], 0) if k.sum() > 400 else None for k in kinds]
    for a, ka in enumerate(kinds):
        for b, kb in enumerate(kinds):
            if a == b or mid[a] is None or mid[b] is None or np.abs(mid[a] - mid[b]).max() < 50:
                continue
            c = im.astype(float)
            near = ka & (nd.distance_transform_edt(~kb) < (34 if 2 in (a, b) else 9))
            q = near & (np.linalg.norm(c - mid[b], axis=2) < np.linalg.norm(c - mid[a], axis=2))
            bad |= near & nd.binary_dilation(q, iterations=3)
    return bad


def no_leak(fill, base, gap):
    """A pocket or a fold at the edge of the pictures must not run on across the gap (for a style with "plain_flank": one without stripes)."""
    mid = lambda X: np.stack(
        [
            cv2.resize(
                nd.median_filter(X[::4, ::4, c], size=(45, 1), mode='nearest').astype(np.float32),
                X.shape[1::-1],
                interpolation=cv2.INTER_LINEAR,
            )
            for c in range(3)
        ],
        -1,
    )
    F, B = mid(fill), mid(base)
    leak = gap & (np.abs(fill - F).max(2) > 14) & (np.abs(base - B).max(2) < 22)
    leak = nd.binary_dilation(leak, np.ones((7, 1))) & gap & (np.abs(base - B).max(2) < 22)
    a = nd.gaussian_filter(leak.astype(np.float32), 1.5)[..., None]
    return fill * (1 - a) + F * a


def bake(J, b, st, base, views=None, old=False):
    """Every point of the atlas takes its colour from the pictures that see it straight on. What no picture sees goes on from its neighbours at the same height, or with old keeps its colour."""
    d = drawn(b, st)
    uv = J.UV[J.T] * [1, -1] + [0, 1]
    P3 = np.concatenate([uv * SIZE, np.zeros((len(uv), 3, 1))], -1)
    I, B, _ = raster(P3, SIZE, SIZE)
    on = I >= 0
    t = J.T[I[on]]
    bc = B[on][:, :, None]
    P = (J.V[t] * bc).sum(1)
    N = (J.N[t] * bc).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    part = J.part[I[on]]
    C = np.zeros((len(P), 3))
    A = np.zeros(len(P))
    best = np.zeros(len(P))
    w = J.w
    V = np.r_[w.V, J.V]
    T = np.r_[w.T, J.T + len(w.V)]
    n = len(w.T)
    outer = ~np.isin(part, ('lining', 'rim'))
    for v in views or VIEWS:
        f = f'{d}/{v}.jpg'
        if not os.path.exists(f):
            continue
        im = cv2.imread(f)[..., ::-1].copy()
        W, H = VIEWS[v]['px']
        X, fw = pixels(V, v)
        II, BB, Z = raster(X[T], W, H)
        mine = II >= n
        own = np.where(mine, II - n, 0)
        mine &= ~np.isin(J.part, ('lining', 'rim'))[own]
        jump = nd.maximum_filter(np.where(II >= 0, Z, -9), 3) - nd.minimum_filter(np.where(II >= 0, Z, -9), 3) > 0.012
        good = nd.binary_erosion(mine & ~jump, iterations=2, border_value=0)
        bare = cv2.imread(f'{ROOT}/work/look/atlas_{w.id}.png')[..., ::-1]
        m = (II >= 0) & (II < n)
        q = (w.UV[np.where(m, II, 0)] * BB[..., None]).sum(2)
        c = bare[
            (q[..., 1] * bare.shape[0]).astype(int).clip(0, bare.shape[0] - 1),
            (q[..., 0] * bare.shape[1]).astype(int).clip(0, bare.shape[1] - 1),
        ].astype(int)
        skin = m & (c[..., 0] - c[..., 2] > 40)
        lab, _ = nd.label(np.abs(im.astype(int) - 222).max(2) < 16)
        out = np.isin(lab, [k for k in np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]) if k]) & nd.binary_dilation(II < 0, iterations=25)
        good &= (
            (nd.distance_transform_edt(~(skin | (II < 0))) > 6)
            & (nd.distance_transform_edt(~out) > 5)
            & ~over_border(im, mine, J.part[own])
        )
        i = nd.distance_transform_edt(~good, return_distances=False, return_indices=True)
        im = im[i[0], i[1]].astype(np.float32)  # nothing of the background, the skin or a drawn outline may bleed onto the cloth
        Q, _ = pixels(P, v)
        x, y = Q[:, 0] - 0.5, Q[:, 1] - 0.5
        z = nd.map_coordinates(nd.maximum_filter(Z, 3), [y, x], order=0, mode='nearest')
        near = nd.map_coordinates(good.astype(np.float32), [y, x], order=1, mode='constant')
        face = N @ fw
        see = outer & (Q[:, 2] > z - 0.010)
        lo, hi = (0.38, 0.62) if old else (0.25, 0.5)
        see &= (x > 1) & (y > 1) & (x < W - 2) & (y < H - 2)
        k = see * S(lo, hi, face) * np.maximum(face, 0) ** 4 * (0.05 + 0.95 * near)
        col = np.stack([nd.map_coordinates(im[:, :, c], [y, x], order=1, mode='nearest') for c in range(3)], 1)
        C += col * k[:, None]
        A += k
        best = np.maximum(best, see * near * S(lo, hi, face))
    img = np.zeros((SIZE, SIZE, 3))
    img[on] = C / np.maximum(A, 1e-9)[:, None]
    conf = np.zeros((SIZE, SIZE))
    conf[on] = best
    full = cv2.resize(base, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(float)
    inner = np.zeros((SIZE, SIZE), bool)
    inner[on] = ~outer
    chart = np.zeros((SIZE, SIZE), bool)
    chart[on] = outer
    from tools.jacket import TRUNK, SL, SR, COLLAR, look_up

    plain = look_up(st, b).get('plain_flank')
    for x0, y0, wd, ht in (TRUNK, SL, SR, COLLAR):
        sl = (slice(2 * y0, 2 * (y0 + ht)), slice(2 * x0, 2 * (x0 + wd)))
        c = img[sl].copy()
        k = conf[sl]
        seen = (k > 0.5) & chart[sl]
        seen = nd.minimum_filter1d(seen.astype(np.uint8), 21, axis=0, mode='nearest') > 0
        wrap = (x0, y0) in ((SL[0], SL[1]), (SR[0], SR[1]))
        W = 2 * wd
        fill = c.copy()
        have = np.zeros(k.shape, bool)
        for r in range(2 * ht):
            s = np.nonzero(seen[r])[0]
            if len(s) < max(4, 0.12 * W):
                continue
            s = s[(s > s[0] + 2) | (len(s) < 12)]
            u = np.r_[s - W, s, s + W] if wrap else s
            g = nd.median_filter(c[r, s], (9, 1))
            g = np.r_[g, g, g] if wrap else g
            j = np.searchsorted(u, np.arange(W)).clip(1, len(u) - 1)
            fill[r] = g[np.where(np.arange(W) - u[j - 1] < u[j] - np.arange(W), j - 1, j)]
            have[r] = True  # front and back meet in the middle of the gap, as at a side seam
        i = nd.distance_transform_edt(~have[:, :1].repeat(W, 1), return_distances=False, return_indices=True) if have.any() else None
        fill = fill[i[0], i[1]] if i is not None else fill
        fill = no_leak(fill, full[sl], ~seen) if plain else fill
        low = cv2.GaussianBlur(fill.astype(np.float32), (0, 0), sigmaX=3, sigmaY=1)
        a = nd.gaussian_filter(np.where(chart[sl], k, 0), 2)[:, :, None]
        a = np.minimum(a, k[:, :, None])
        full[sl] = c * a + (full[sl] if old else low) * (1 - a)
    full[inner] = cv2.resize(base, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)[inner]
    keep = chart | inner
    i = nd.distance_transform_edt(~keep, return_distances=False, return_indices=True)
    return full[i[0], i[1]].clip(0, 255).astype(np.uint8)


ASK = """Edit the first picture. It shows a 3D game character from the {side}, wearing {words}. Redraw only the surface of the jacket as clean, crisp anime cel shading: flat base colours, one flat shadow tone per colour with sharp borders, thin dark even line art, a few natural cloth folds that follow the arm and the body. Repair what is broken now: doubled or crossed seam lines on the shoulders, ragged borders, blurry or torn patches, smeared stripes and ribbing, wavy bands. {extra}One single clean armhole seam per sleeve. Keep every panel, stripe, pocket, badge and button at the place where the first picture has it, and add none. Keep the outline of the jacket, the body, arms, neck, head, trousers and the plain grey background exactly where they are: same size, same position, same camera, pixel for pixel, no outline around the figure, no cast shadow on the background. The light is even: no rim light and no highlight along the outline of arms and shoulders. The second picture shows the design of the jacket, take only style and colours from it. No text."""
SIDE = {
    'front': 'front',
    'back': 'back',
    'left': 'side, her or his left arm towards the camera',
    'right': 'side, the right arm towards the camera',
}


def ask(b, st, v, render, out):
    from tools.jacket import look_up

    c = look_up(st, b)
    side = v in ('left', 'right')
    ex = (
        'The front and back edges of this view are already clean, so carry their lines and shadows on without a break. The blurry pale patches and the rows of short parallel creases on top of the shoulder are faults of the render: make them plain cloth in the base colour. '
        if side
        else 'Where the front stands open, its edge is one straight clean border with the zip or the facing right on it, and no dark band of the shirt on the cloth beside it. '
        if v == 'front'
        else ''
    )
    if v == 'right' and st in ('bomber', 'rescue'):
        ex += 'There is no pocket or pouch on this sleeve. '
    p = ASK.format(side=SIDE[v], words=c['words'], extra=ex)
    ref = f'{ROOT}/pilots/{b}/refs/jacket_{st}/{dict(front="front", back="back").get(v, "left_side")}.png'
    base = cv2.imread(render)[..., ::-1].copy()
    best = (0,)
    for t in range(3):
        raw = f'{render[:-4]}_new{t}.png'
        r = subprocess.run(
            [*project.DRAW, '--ratio', VIEWS[v]['ratio'], '--prompt', p, '--refs', render, ref, '--out', raw],
            capture_output=True,
            text=True,
        )
        if r.returncode or not os.path.exists(raw):
            print(b, st, v, 'no picture:', (r.stderr or r.stdout)[-300:].replace('\n', ' '), flush=True)
            continue
        new, cc, off = align(base, cv2.imread(raw)[..., ::-1].copy())
        print(b, st, v, 'match %.3f, moved %.1f px' % (cc, off), flush=True)
        if cc > best[0]:
            best = (cc, new)
        if cc > 0.95:
            break
    if best[0] < 0.92:
        return False  # fur and torn edges in the render keep a good picture below .95, a wrong one stays below .9
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(
        out, best[1][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    )
    return True


def redraw(b, st, only=()):
    """Front and back first. The sides are then rendered with the new front and back on, so that lines meet."""
    from tools.jacket import build

    J, pics = build(f'{b}_casual', st)
    d, o = folder(b, st), drawn(b, st)
    want = [v for v in VIEWS if (v in only if only else not os.path.exists(f'{o}/{v}.jpg'))]
    for pair in (('front', 'back'), ('left', 'right')):
        todo = [v for v in pair if v in want]
        if not todo:
            continue
        alb = pics[0]
        if pair[0] == 'left':
            alb = bake(J, b, st, pics[0], views=('front', 'back'), old=True)
        for v in todo:
            cv2.imwrite(
                f'{d}/{v}.png',
                (clean_edge(J, flat(J, alb, v), v) if v == 'front' and J.c.get('open') and b == 'male' else flat(J, alb, v))[..., ::-1],
            )
            ask(b, st, v, f'{d}/{v}.png', f'{o}/{v}.jpg')
    look(J, b, st, pics)


def look(J, b, st, pics):
    from tools.raster import shoot

    alb = bake(J, b, st, pics[0])
    cv2.imwrite(f'{folder(b, st)}/atlas.png', alb[..., ::-1])
    w = J.w
    body = cv2.resize(cv2.imread(f'{ROOT}/work/look/atlas_{w.id}.png')[..., ::-1], (SIZE, SIZE))
    tex = np.concatenate([body, alb], 1)
    V = np.r_[w.V, J.V]
    T = np.r_[w.T, J.T + len(w.V)]
    from tools.jacket import vnormals

    n = np.r_[vnormals(w.V, w.T), J.N]
    UV = np.r_[(w.UV * [1, -1] + [0, 1]) * [0.5, 1], J.UV[J.T] * [0.5, 1] + [0.5, 0]]
    R = [
        shoot(V, T, UV, n, tex, yaw=y, pitch=p, c=(0, 1.29, 0), span=0.72, size=(620, 620), light=0.35)
        for y, p in ((0, 4), (45, 8), (90, 4), (135, 8), (180, 4), (225, 8), (270, 4), (315, 8))
    ]
    cv2.imwrite(f'{folder(b, st)}/look.png', np.vstack([np.hstack(R[:4]), np.hstack(R[4:])])[..., ::-1])


# ---- the pilots themselves: the clothes of an outfit from the hips up, drawn again the same way over the painted atlas
BODY = {
    'front': dict(yaw=0, pitch=18, c=(0, 1.27, 0), px=(1200, 896), span=0.74, ratio='4:3'),
    'back': dict(yaw=180, pitch=18, c=(0, 1.27, 0), px=(1200, 896), span=0.74, ratio='4:3'),
    'left': dict(yaw=90, pitch=32, c=(0, 1.27, -0.02), px=(896, 1200), span=0.74, ratio='3:4'),
    'right': dict(yaw=270, pitch=32, c=(0, 1.27, -0.02), px=(896, 1200), span=0.74, ratio='3:4'),
}
ASK_BODY = """Edit the first picture. It shows a 3D game character from {side} and a little from above, wearing {words}. Redraw only the surface of the clothes as clean, crisp anime cel shading: flat base colours, one flat shadow tone per colour with sharp borders, thin dark even line art, a few natural cloth folds. Repair what is broken now: {broken}. {extra}Keep every part, seam, badge and button at the place where the first picture has it, and add none. Keep the outline of the clothes, the body, arms, hands, neck, head, face and the plain grey background exactly where they are: same size, same position, same camera, pixel for pixel, no outline around the figure, no cast shadow on the background. The light is even: no rim light and no highlight along the outline of arms and shoulders. The second picture shows the design of the clothes, take only style and colours from it. No text."""


class Pilot:
    """One outfit in its rest pose, with a texture place per triangle corner."""

    def __init__(s, id):
        from tools.rig import PilotRig, weights
        from tools.raster import Body
        from tools.jacket import vnormals

        s.id = id
        s.b, s.o = project.split(id)
        s.V, _ = weights(id, PilotRig(id))
        b = Body(id)
        s.T = b.T
        s.UV = b.UV * [1, -1] + [0, 1]
        s.N = vnormals(s.V, s.T)
        s.hd = np.load(f'{ROOT}/work/body/{id}.npz')['ishead']
        s.look = project.paint(id).get('redraw', {})
        s.dir = f'{ROOT}/pilots/{s.b}/drawn/{s.o}'

    def pixels(s, P, v):
        q = BODY[v]
        w, h = q['px']
        r, u, f = camera(q['yaw'], q['pitch'])
        k = h / q['span']
        X = P - np.array(q['c'])
        return np.stack([w / 2 + k * (X @ r), h / 2 - k * (X @ u), X @ f], -1), f

    def flat(s, alb, v, ss=2):
        W, H = [ss * k for k in BODY[v]['px']]
        X, _ = s.pixels(s.V, v)
        I, B, _ = raster(X[s.T] * [ss, ss, 1], W, H)
        m = I >= 0
        p = (s.UV[I[m]] * B[m][:, :, None]).sum(1)
        out = np.full((H, W, 3), 222.0)
        out[m] = np.stack(
            [
                nd.map_coordinates(
                    alb[:, :, k].astype(np.float32), [p[:, 1] * alb.shape[0] - 0.5, p[:, 0] * alb.shape[1] - 0.5], order=1, mode='nearest'
                )
                for k in range(3)
            ],
            1,
        )
        return cv2.resize(out.astype(np.float32), BODY[v]['px'], interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)


skin = lambda c: (lambda r, g, b: (r - b > 40) & (g < 0.775 * r) & (b > 0.46 * r))(*np.moveaxis(np.asarray(c, float), -1, 0))


def tone(new, base, m):
    """The picture takes over the tones of the render: for each brightness, the usual difference is taken off."""
    a, b = (cv2.GaussianBlur(k.astype(np.float32), (0, 0), 2) for k in (new, base))
    d = (b - a)[m]
    l = a[m].mean(1)
    ok = np.abs(d).max(1) < 30
    d, l = d[ok], l[ok]
    e = np.unique(np.quantile(l, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]))
    c = []
    o = []
    for x, y in zip(e[:-1], e[1:]):
        q = (l >= x) & (l <= y)
        c.append(np.median(l[q]))
        o.append(np.median(d[q], 0))
    L = new.astype(float).mean(2)
    return np.clip(new + np.stack([np.interp(L, c, [k[j] for k in o]) for j in range(3)], -1), 0, 255)


def bake_pilot(p, base, views=None):
    """The atlas with the drawn clothes on it. Skin, head and hands stay as painted, and so does all that no picture sees straight on."""
    H, W_ = base.shape[:2]
    I, B, _ = raster(np.concatenate([p.UV * [W_, H], np.zeros((len(p.UV), 3, 1))], -1), W_, H)
    on = I >= 0
    t = p.T[I[on]]
    bc = B[on][:, :, None]
    P = (p.V[t] * bc).sum(1)
    N = (p.N[t] * bc).sum(1)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    hd = p.hd[t].any(1)
    full = base.astype(float)
    first = np.zeros((H, W_))
    lapel = (np.abs(P[:, 0]) < p.look.get('front_first', 0)) & (P[:, 2] > 0) & (P[:, 1] > 1.34)
    for x0, y0, x1, y1 in p.look.get('front_boxes', []):
        lapel |= (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1) & (P[:, 2] > 0)  # a ribbon bar that reaches further out
    bare = skin(base[on]) & ~lapel | hd  # pins and lapels: the front picture goes first
    for v in views or BODY:
        f = f'{p.dir}/{v}.jpg'
        if not os.path.exists(f):
            continue
        im = cv2.imread(f)[..., ::-1].copy()
        W, Hh = BODY[v]['px']
        X, fw = p.pixels(p.V, v)
        II, _, Z = raster(X[p.T], W, Hh)
        was = p.flat(base, v)
        jump = nd.maximum_filter(np.where(II >= 0, Z, -9), 3) - nd.minimum_filter(np.where(II >= 0, Z, -9), 3) > 0.012
        naked = nd.binary_opening(skin(was), iterations=1) & (II >= 0)
        lab, _ = nd.label(np.abs(im.astype(int) - 222).max(2) < 16)
        out = np.isin(lab, [k for k in np.unique(np.r_[lab[0], lab[:, 0], lab[:, -1]]) if k]) & nd.binary_dilation(II < 0, iterations=25)
        good = (
            nd.binary_erosion((II >= 0) & ~jump & ~naked, iterations=2, border_value=0)
            & (nd.distance_transform_edt(~(naked | (II < 0))) > 4)
            & (nd.distance_transform_edt(~out) > 5)
        )
        im = tone(im, was, good)
        raw = im.astype(np.float32)
        i = nd.distance_transform_edt(~good, return_distances=False, return_indices=True)
        im = im[i[0], i[1]].astype(np.float32)
        own = lapel & (v == 'front')
        Q, _ = p.pixels(P, v)
        x, y = Q[:, 0] - 0.5, Q[:, 1] - 0.5
        z = nd.map_coordinates(nd.maximum_filter(Z, 3), [y, x], order=0, mode='constant', cval=9)
        near = nd.map_coordinates(good.astype(np.float32), [y, x], order=1, mode='constant')
        frame = S(4, 50, np.minimum.reduce([x, y, W - x, Hh - y]))
        lo, hi = (0.52, 0.62) if BODY[v]['yaw'] % 180 == 0 else (0.46, 0.56)
        k = np.zeros((H, W_))
        near = np.where(own, 1, near)
        k[on] = (
            (Q[:, 2] > z - np.where(own, 0.03, 0.010))
            * near
            * np.where(own, S(0.15, 0.3, N @ fw), S(lo, hi, N @ fw))
            * frame
            * ~bare
            * (1 - S(0.5, 0.62, N[:, 1]) * (BODY[v]['yaw'] % 180 == 0) * ~own)
        )
        k = np.minimum(nd.gaussian_filter(k, 2), k)[:, :, None]
        if v == 'front':
            first[on] = nd.gaussian_filter((k[:, :, 0] > 0.5).astype(float), 1)[on] * lapel
        elif BODY[v]['yaw'] % 180:
            k = k * (1 - first[:, :, None])
        col = np.zeros((H, W_, 3))
        col[on] = np.stack([nd.map_coordinates(im[:, :, c], [y, x], order=1, mode='nearest') for c in range(3)], 1)
        col[on] = np.where(
            own[:, None], np.stack([nd.map_coordinates(raw[:, :, c], [y, x], order=1, mode='nearest') for c in range(3)], 1), col[on]
        )
        full = (
            full * (1 - k) + col * k
        )  # one picture over the other, never a mean of two: a mean shows every badge twice. The tops of the shoulders belong to the side pictures
    for *c, r in p.look.get(
        'plain', []
    ):  # a spot the drawing put in an unlucky place: painted over with the cloth around it, on both sides
        for sg in (1, -1):
            d = np.linalg.norm(P - np.array(c) * [sg, 1, 1], axis=1)
            g = np.ptp(full[on], axis=1) < 40
            col = np.median(full[on][(d > r) & (d < 1.5 * r) & g], 0)
            m = np.zeros(on.shape, bool)
            m[on] = (d < r) & g
            a = nd.gaussian_filter(m.astype(float), 1)[..., None]
            full = full * (1 - a) + col * a
    if 'shirt' in p.look:
        full = clean_shirt(full, on, P, hd, p.look['shirt'])
    i = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
    return full[i[0], i[1]].clip(0, 255).astype(np.uint8)


def clean_shirt(full, on, P, hd, q):
    """The band of a shirt collar behind the tie knot: cloth, though the drawings show the neck there."""
    m = np.zeros(on.shape, bool)
    c = full[on]
    m[on] = (
        ~hd
        & (P[:, 1] > q['from'])
        & (
            (c[:, 0] > c[:, 2] + 12) & (c.min(1) > 70) & (c[:, 2] > 0.55 * c[:, 0]) & (np.abs(P[:, 0]) < 0.062)
            | (np.abs(P[:, 0]) < q['half']) & (P[:, 2] > 0) & (P[:, 1] > q['knot'])
        )
    )
    cloth = np.zeros(on.shape, bool)
    cloth[on] = ~hd & (P[:, 1] > q['from']) & (full[on].max(1) > 70)
    m = nd.binary_dilation(m, iterations=3) & cloth
    m[on] |= ~hd & (np.abs(P[:, 0]) < q['half']) & (P[:, 2] > 0) & (P[:, 1] > q.get('top', 9))
    a = nd.gaussian_filter(m.astype(float), 1)[..., None]
    full = full * (1 - a) + np.array(q['colour'], float) * a
    # thin lines on the white collar and white scraps on the coat beside it go over to the colour around them; the outline between the two stays
    i = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
    near = full[i[0], i[1]].clip(0, 255).astype(np.uint8)
    med = cv2.medianBlur(near, q.get('tidy', 25)).astype(float)
    zone = np.zeros(on.shape, bool)
    zone[on] = ~hd & (P[:, 1] > q['from']) & (np.abs(P[:, 0]) < 0.105)
    coat = nd.binary_opening(near.max(2) < 100, iterations=3)
    r, b = near[..., 0].astype(float), near[..., 2]
    gold = nd.binary_dilation((r > 110) & (b < 0.6 * r), iterations=4)
    line = (med.min(2) > 150) & (np.abs(near - med).max(2) > 7) & (nd.distance_transform_edt(~coat) > 13)
    scrap = (med.max(2) < 95) & (near.max(2) > 85) & ~gold
    m = nd.binary_dilation((line | scrap) & zone, iterations=2) & zone & ~(nd.binary_dilation(coat, iterations=5) & (med.min(2) > 150))
    a = nd.gaussian_filter(m.astype(float), 1)[..., None]
    return shirt_edge(full * (1 - a) + med * a, on, P, hd, q)


def shirt_edge(full, on, P, hd, q):
    """The outer edge of the shirt collar beside the coat, where the front and the side pictures meet: one smooth line in place of a torn one."""
    i = nd.distance_transform_edt(~on, return_distances=False, return_indices=True)
    near = full[i[0], i[1]].clip(0, 255).astype(np.uint8)
    med = cv2.medianBlur(near, q.get('tidy', 25))
    z = np.zeros(on.shape)
    z[on] = ~hd & (P[:, 1] > q['from'] - 0.004) & (np.abs(P[:, 0]) > q.get('edge', 0.036)) & (np.abs(P[:, 0]) < 0.1)
    z = z[i[0], i[1]] * nd.binary_dilation(on, iterations=6)
    white = nd.gaussian_filter((med.min(2) > 120).astype(float), q.get('even', 5)) > 0.5
    d = nd.gaussian_filter(nd.distance_transform_edt(white) - nd.distance_transform_edt(~white), 2)

    def side(m):
        k = nd.distance_transform_edt(~m, return_distances=False, return_indices=True)
        return nd.gaussian_filter(med[k[0], k[1]].astype(float), (1.5, 1.5, 0))

    inside, outside = side(white & (d > 7) & (med.min(2) > 150)), side(~white & (d < -7) & (med.max(2) < 95))
    t = np.clip(d + 0.5, 0, 1)[..., None]
    new = inside * t + outside * (1 - t)
    line = np.clip(q.get('line', 1.5) + 0.5 - np.abs(d), 0, 1)[..., None]
    new = new * (1 - line) + np.array([18, 18, 16.0]) * line
    a = (nd.gaussian_filter(z.astype(float), 2) * np.clip((9 - np.abs(d)) / 3, 0, 1))[..., None]
    return full * (1 - a) + new * a


SIDE_BODY = {
    'front': 'the front',
    'back': 'the back',
    'left': 'the side, the left arm towards the camera',
    'right': 'the side, the right arm towards the camera',
}


def redraw_pilot(id, only=()):
    p = Pilot(id)
    f = f'{ROOT}/work/look/painted_{id}.png'
    base = cv2.imread(f if os.path.exists(f) else f'{ROOT}/work/look/atlas_{id}.png')[..., ::-1]
    d = f'{ROOT}/work/redraw/bodies/{id}'
    os.makedirs(d, exist_ok=True)
    os.makedirs(p.dir, exist_ok=True)
    want = [v for v in BODY if (v in only if only else not os.path.exists(f'{p.dir}/{v}.jpg'))]
    for pair in (('front', 'back'), ('left', 'right')):
        alb = bake_pilot(p, base, ('front', 'back')) if pair[0] == 'left' else base
        for v in (k for k in pair if k in want):
            was = p.flat(alb, v)
            r = f'{d}/{v}.png'
            cv2.imwrite(r, was[..., ::-1])
            ex = p.look.get('extra', '') + (
                ' The front and back edges of this view are already clean, so carry their lines and shadows on without a break.'
                if pair[0] == 'left'
                else ''
            )
            for t in range(3):
                raw = f'{d}/{v}_new{t}.png'
                q = subprocess.run(
                    [
                        *project.DRAW,
                        '--ratio',
                        BODY[v]['ratio'],
                        '--prompt',
                        ASK_BODY.format(side=SIDE_BODY[v], words=p.look['words'], broken=p.look['broken'], extra=ex.strip() + ' '),
                        '--refs',
                        r,
                        f'{ROOT}/pilots/{p.b}/refs/{p.o}/{dict(front="front", back="back", left="left_side", right="right_side")[v]}.png',
                        '--out',
                        raw,
                    ],
                    capture_output=True,
                    text=True,
                )
                if q.returncode or not os.path.exists(raw):
                    print(id, v, 'no picture:', (q.stderr or q.stdout)[-300:].replace('\n', ' '), flush=True)
                    continue
                new, cc, off = align(was, cv2.imread(raw)[..., ::-1].copy())
                print(id, v, 'match %.3f, moved %.1f px' % (cc, off), flush=True)
                if cc > 0.95:
                    cv2.imwrite(
                        f'{p.dir}/{v}.jpg',
                        new[..., ::-1],
                        [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
                    )
                    break
    look_pilot(p, base, d)


def painted(id):
    f = f'{ROOT}/work/look/painted_{id}.png'
    return cv2.imread(f if os.path.exists(f) else f'{ROOT}/work/look/atlas_{id}.png')[..., ::-1]


def ask_pilot(id):
    p = Pilot(id)
    d = f'{ROOT}/work/redraw/bodies/{id}/ask'
    os.makedirs(d, exist_ok=True)
    for v in BODY:
        cv2.imwrite(f'{d}/{v}.png', p.flat(painted(id), v)[..., ::-1])
        open(f'{d}/{v}.txt', 'w').write(
            ASK_BODY.format(side=SIDE_BODY[v], words=p.look['words'], broken=p.look['broken'], extra=p.look.get('extra', '').strip() + ' ')
        )


def take_pilot(id, v, file):
    p = Pilot(id)
    was = p.flat(painted(id), v)
    new, cc, off = align(was, cv2.imread(file)[..., ::-1].copy())
    print(id, v, 'match %.3f, moved %.1f px' % (cc, off), 'taken' if cc > 0.92 else 'NOT taken', flush=True)
    if cc > 0.92:
        os.makedirs(p.dir, exist_ok=True)
        q = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
        cv2.imwrite(f'{p.dir}/{v}.jpg', new[..., ::-1], q)


def look_pilot(p, base, d):
    from tools.raster import shoot

    alb = bake_pilot(p, base)
    cv2.imwrite(f'{d}/atlas.png', alb[..., ::-1])
    cam = (
        (0, 8, 0, 1.28, 0.72),
        (45, 20, 0, 1.28, 0.72),
        (90, 16, 0, 1.28, 0.72),
        (180, 8, 0, 1.28, 0.72),
        (270, 16, 0, 1.28, 0.72),
        (30, 35, 0.08, 1.38, 0.36),
        (90, 35, 0.1, 1.38, 0.36),
        (150, 35, 0.1, 1.38, 0.36),
    )
    for n, a in (('look', alb), ('look_before', base)):
        R = [
            shoot(p.V, p.T, p.UV * [1, -1] + [0, 1], p.N, a, yaw=y, pitch=q, c=(x, h, 0), span=s, size=(620, 620), light=0.35)
            for y, q, x, h, s in cam
        ]
        cv2.imwrite(f'{d}/{n}.png', np.vstack([np.hstack(R[:4]), np.hstack(R[4:])])[..., ::-1])


if __name__ == '__main__':
    if sys.argv[1:2] in (['draw'], ['pilot']) and not project.DRAW:
        sys.exit('NDIV_DRAW is not set: the command of your image model. See docs/redrawing-clothes.md.')
    import warnings

    warnings.filterwarnings('ignore')
    from tools.jacket import build

    cmd, b = sys.argv[1:3]
    if cmd == 'pilot':
        for a in sys.argv[2:]:
            i, *only = a.split(':')
            redraw_pilot(i, only[0].split(',') if only else ())
        sys.exit()
    if cmd == 'ask':
        for a in sys.argv[2:]:
            ask_pilot(a)
        sys.exit()
    if cmd == 'take':
        for a, f in zip(sys.argv[2::2], sys.argv[3::2]):
            take_pilot(*a.split(':'), f)
        sys.exit()
    for a in sys.argv[3:]:
        st, *only = a.split(':')
        only = only[0].split(',') if only else ()
        if cmd == 'draw':
            redraw(b, st, only)
        else:
            J, pics = build(f'{b}_casual', st)
            if cmd == 'look':
                look(J, b, st, pics)
            elif cmd == 'bake':
                cv2.imwrite(f'{ROOT}/work/look/jacket_{b}_{st}.png', bake(J, b, st, pics[0])[..., ::-1])
            else:
                for v in VIEWS:
                    cv2.imwrite(f'{folder(b, st)}/{v}.png', flat(J, pics[0], v)[..., ::-1])
