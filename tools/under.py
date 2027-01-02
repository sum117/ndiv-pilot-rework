"""The body of an outfit that is only ever seen under a jacket. under.py female_undersuit
The game swaps the hardsuit for a second file as soon as she wears a jacket. In that file the armour that a jacket hides (shoulder pads, back plates, hip clasps)
is drawn in to the surface of a slimmer outfit, so the cloth can follow her figure. Everything a jacket leaves visible keeps its shape and its texture."""

import sys, shutil, numpy as np, igl, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project
from tools.raster import Body, raster

name = sys.argv[1]
b = project.split(name)[0]
q = project.outfit(name)['under_jacket']
src, slim = f'{b}_{project.outfit(name)["like"]}', f'{b}_{q["slim"]}'
S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
d = dict(np.load(f'work/body/{src}.npz', allow_pickle=True))
V = d['V'].copy()
M = Body(src)
mine = M.T[~d['isheadF'][M.TF]]


def stand(id):
    """Another body, standing on this outfit's own joints: its points, its triangles without the head, their corners in its picture, and its weights."""
    B = Body(id)
    j, k = (dict(zip(e['jn'], e['jp'])) for e in (d, B.d))
    P = B.V.copy()
    ax = np.abs(P[:, 0])
    arm = S(0.10, 0.16, ax)
    tr = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01']
    ar = ['upperarm_l', 'lowerarm_l', 'hand_l']
    D = lambda n: np.array([j[x] - k[x] for x in n])
    for c in (1, 2):
        P[:, c] += (1 - arm) * np.interp(P[:, 1], [k[x][1] for x in tr], D(tr)[:, c]) + arm * np.interp(
            ax, [k[x][0] for x in ar], D(ar)[:, c]
        )
    on = ~B.d['isheadF'][B.TF]
    return P, B.T[on], B.UV[on], dict(zip(B.d['wb'], B.d['W'].T))


def near(V, P, T):
    """How far each point is outside of a body, the triangle next to it, its closest point there and the weights of that triangle's corners."""
    sd, f, c = igl.signed_distance(V, P, T.astype(np.int64), sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[:3]
    c = np.ascontiguousarray(c)
    return sd, f, c, np.asarray(igl.barycentric_coordinates(c, *[np.ascontiguousarray(P[T[f][:, i]]) for i in range(3)]))


P, T, _, W = stand(slim)
sd, f, c, bc = near(V, P, T)
fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
vn = np.zeros_like(P)
np.add.at(vn, T.ravel(), np.repeat(fn, 3, 0))
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
F = T[f]
nn = (vn[F] * bc[:, :, None]).sum(1)
nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
x, y = np.abs(V[:, 0]), V[:, 1]
a = q['above']
w = S(a[0], a[1], y) * (1 - S(q['cuff'][0], q['cuff'][1], x))
on = ~d['ishead']
if 'collar' in q:  # (the collar keeps its shape)
    V += (w * (1 - S(*q['collar'], y) * (1 - S(0.095, 0.125, x))) * on * (sd > -q['gap']))[:, None] * (c - q['gap'] * nn - V)
else:  # a wide collar becomes as narrow as the slim one: each height and direction around the neck has one scale, so its inside follows its outside, but it stays outside of the neck
    N, H = (d['jp'][list(d['jn']).index(n)] for n in ('neck_01', 'Head'))
    axis = lambda y: np.interp(y, [N[1], H[1]], [N[2], H[2]])
    ring = lambda p: (np.arctan2(p[:, 0], p[:, 2] - axis(p[:, 1])), np.hypot(p[:, 0], p[:, 2] - axis(p[:, 1])))
    foot, top = q['neck']
    A, Y = 36, np.arange(foot - 0.02, top + 0.02, 0.005)

    def widest(p, t):
        """The radius of a collar at each height and direction."""
        g = np.array([(a, b, 12 - a - b) for a in range(13) for b in range(13 - a)]) / 12
        t = t[(p[t][:, :, 1].max(1) > Y[0] - 0.01) & (np.abs(p[t][:, :, 0]).min(1) < 0.14)]
        e = np.einsum('gi,tic->tgc', g, p[t]).reshape(-1, 3)
        a, r = ring(e)
        R = np.zeros((len(Y), A))
        n = np.round((e[:, 1] - Y[0]) / 0.005).astype(int)
        m = (n >= 0) & (n < len(Y)) & (np.abs(e[:, 0]) < 0.14)
        np.maximum.at(R, (n[m], (np.floor((a[m] / (2 * np.pi) + 0.5) * A)).astype(int) % A), r[m])
        for i in range(1, len(Y)):  # (above its edge a collar goes on as wide as it ends)
            R[i] = np.where(R[i] > 0, R[i], R[i - 1])
        return R

    thin, wide = widest(P, T), widest(V, mine)
    k = np.where((thin > 0) & (wide > 0), np.minimum(1, (thin - q['gap']) / np.maximum(wide, 0.01)), 1)
    for _ in range(2):
        k = (np.roll(k, 1, 1) + 2 * k + np.roll(k, -1, 1)) / 4
        k[1:-1] = (k[:-2] + 2 * k[1:-1] + k[2:]) / 4
    a, r = ring(V)
    u = (a / (2 * np.pi) + 0.5) * A - 0.5
    i, h = np.floor(u).astype(int), np.clip((y - Y[0]) / 0.005, 0, len(Y) - 1.001)
    n = h.astype(int)
    at = lambda k, n: k[n, i % A] * (1 - u + i) + k[n, (i + 1) % A] * (u - i)
    of = lambda k: at(k, n) * (1 - h + n) + at(k, n + 1) * (h - n)
    f = np.minimum(1, np.maximum(of(k), (of(widest(V, M.T[d['isheadF'][M.TF]])) + 0.003) / np.maximum(r, 1e-6)))
    z = axis(y)
    neck = np.c_[V[:, 0] * f, y, z + (V[:, 2] - z) * f]
    col = S(foot, foot + 0.03, y) * (1 - S(0.10, 0.14, r))
    body = np.where((sd > -q['gap'])[:, None], c - q['gap'] * nn, V)
    hand = d['jp'][list(d['jn']).index('hand_l')][0]
    turn = S(*q['above'], y) * (1 - S(hand - 0.025, hand, x)) * on  # (all of it moves with the sleeve, down to the hand)
    d['W'] += turn[:, None] * ((np.stack([W[n] for n in d['wb']], 1)[F] * bc[:, :, None]).sum(1) - d['W'])
    V += (w * on)[:, None] * (col[:, None] * neck + (1 - col)[:, None] * body - V)
gone = np.linalg.norm(V - d['V'], axis=1)
d['V'] = V
print(name, 'points drawn in', int((gone > 0.001).sum()), 'most %.3f m' % gone.max())
np.savez(f'work/body/{name}.npz', **d)
shutil.copy(f'work/body/{src}_texels.npz', f'work/body/{name}_texels.npz')
for t in ('mr', 'iris', 'atlas'):
    shutil.copy(f'work/look/{t}_{src}.png', f'work/look/{t}_{name}.png')
if (
    'cloth' in q
):  # (plates come off as a whole: above this height the cloth of another outfit shows, with its folds, and plain cloth where that outfit has none)
    h = q['cloth']
    P, T, UV, _ = stand(f'{b}_{h["from"]}')
    A = cv2.imread(f'work/look/atlas_{src}.png')
    n = len(A)
    I, K, _ = raster(np.stack([M.UV[..., 0], 1 - M.UV[..., 1]], -1) * n, (n, n))
    on = (I >= 0) & ~d['isheadF'][M.TF][np.maximum(I, 0)]
    was, now = ((X[M.T[I[on]]] * K[on][:, :, None]).sum(1) for X in (M.V, V))
    m = (was[:, 1] > h['above']) & (np.abs(was[:, 0]) < q['cuff'][0])
    on[on] = m
    _, f, _, bc = near(now[m], P, T)
    uv = (UV[f] * bc[:, :, None]).sum(1)
    uv[:, 1] = 1 - uv[:, 1]
    hole = (I < 0).astype(np.uint8)  # (the pixels around a piece of the picture take the colour of its edge)
    far, lab = cv2.distanceTransformWithLabels(hole, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    first = np.zeros(lab.max() + 1, np.int64)
    first[lab[I >= 0]] = np.flatnonzero(I >= 0)
    edge = np.flatnonzero((I < 0) & (far < 16))
    to = first[lab.ravel()[edge]]
    edge, to = (e[on.ravel()[to]] for e in (edge, to))
    for t in ('atlas', 'mr'):
        a, o = (cv2.imread(f'work/look/{t}_{x}.png') for x in (src, f'{b}_{h["from"]}'))
        small, size = a.shape[1::-1], np.array(o.shape[1::-1])
        a = cv2.resize(a, (n, n), interpolation=cv2.INTER_NEAREST)
        x, y = ((uv * size - 0.5).astype(np.float32)).T
        k = 30000
        col = np.concatenate(
            [
                cv2.remap(o, x[i : i + k, None], y[i : i + k, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
                for i in range(0, len(x), k)
            ]
        )
        if t == 'atlas':
            other = col.max(1) > h['light']
        col[other] = h['plain'][::-1] if t == 'atlas' else np.median(col[~other], 0)
        a[on] = col
        a.reshape(-1, a.shape[2])[edge] = a.reshape(-1, a.shape[2])[to]
        cv2.imwrite(f'work/look/{t}_{name}.png', cv2.resize(a, small, interpolation=cv2.INTER_AREA))
