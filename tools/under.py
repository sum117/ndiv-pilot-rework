"""The body of an outfit that is only ever seen under a jacket. under.py female_undersuit
The game swaps the hardsuit for a second file as soon as she wears a jacket. In that file the armour that a jacket hides (shoulder pads, back plates, hip clasps)
is drawn in to the surface of a slimmer outfit, so the cloth can follow her figure. Everything a jacket leaves visible keeps its shape and its texture."""

import sys, shutil, numpy as np, igl

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project
from tools.raster import Body

name = sys.argv[1]
b = project.split(name)[0]
q = project.outfit(name)['under_jacket']
src, slim = f'{b}_{project.outfit(name)["like"]}', f'{b}_{q["slim"]}'
S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
d = dict(np.load(f'work/body/{src}.npz', allow_pickle=True))
B = Body(slim)
s = B.d
j, k = (dict(zip(e['jn'], e['jp'])) for e in (d, s))
V = d['V'].copy()
P = B.V.copy()
# the slim body stands on this outfit's own joints
ax = np.abs(P[:, 0])
arm = S(0.10, 0.16, ax)
tr = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01']
ar = ['upperarm_l', 'lowerarm_l', 'hand_l']
D = lambda n: np.array([j[x] - k[x] for x in n])
for c in (1, 2):
    P[:, c] += (1 - arm) * np.interp(P[:, 1], [k[x][1] for x in tr], D(tr)[:, c]) + arm * np.interp(ax, [k[x][0] for x in ar], D(ar)[:, c])
T = B.T[~s['isheadF'][B.TF]]
sd, f, c, n = (
    igl.signed_distance(V, P, T.astype(np.int64), sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER, return_normals=True)
    if False
    else (*igl.signed_distance(V, P, T.astype(np.int64), sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[:3], None)
)
fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
vn = np.zeros_like(P)
np.add.at(vn, T.ravel(), np.repeat(fn, 3, 0))
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
F = T[f]
bc = np.asarray(igl.barycentric_coordinates(np.ascontiguousarray(c), *[np.ascontiguousarray(P[F[:, i]]) for i in range(3)]))
nn = (vn[F] * bc[:, :, None]).sum(1)
nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
x, y = np.abs(V[:, 0]), V[:, 1]
a = q['above']
w = S(a[0], a[1], y) * (1 - S(q['cuff'][0], q['cuff'][1], x))
col = S(q['collar'][0], q['collar'][1], y) * (1 - S(0.095, 0.125, x))
w = w * (1 - col) * (~d['ishead']) * (sd > -q['gap'])
V += w[:, None] * (c - q['gap'] * nn - V)
d['V'] = V
print(name, 'points drawn in', int((w > 0.5).sum()), 'most %.3f m' % np.linalg.norm(V - np.load(f'work/body/{src}.npz')['V'], axis=1).max())
np.savez(f'work/body/{name}.npz', **d)
shutil.copy(f'work/body/{src}_texels.npz', f'work/body/{name}_texels.npz')
for t in ('mr', 'iris', 'atlas'):
    shutil.copy(f'work/look/{t}_{src}.png', f'work/look/{t}_{name}.png')
