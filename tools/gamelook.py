"""Finished GLBs as the game shows them: its pose corrections, its tucking under a jacket, any clip and moment. Fast, for checks and sheets.
gamelook.py out.png "pilot.glb[+jacket.glb]" "Clip@time,yaw[,pitch,x,y,z,span]" ...      rest@0 is the rest pose; W=400 H=520 cell size; files without a folder are taken from out/"""

import sys, os, functools, subprocess, ctypes as ct, numpy as np, cv2

ROOT = __file__.rsplit('/', 2)[0]
sys.path.insert(0, ROOT)
from types import SimpleNamespace as NS
from tools.gltfrig import Rig, acc
from tools.armcheck import game_pose, hips

so, src = f'{ROOT}/work/cache/draw.so', f'{ROOT}/tools/native/draw.c'
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
    os.makedirs(f'{ROOT}/work/cache', exist_ok=True)
    t = f'{so}.{os.getpid()}'
    subprocess.run(['gcc', '-O3', '-march=native', '-shared', '-fPIC', src, '-o', t, '-lm'], check=True)
    os.replace(t, so)
LIB = ct.CDLL(so)


def raster(P, w, h):
    """P: triangles x 3 x (x, y, z towards the viewer) in pixels. Gives triangle number, weights and depth per pixel."""
    P = np.ascontiguousarray(P, np.float32)
    I = np.full((h, w), -1, np.int32)
    B = np.zeros((h, w, 3), np.float32)
    Z = np.full((h, w), -1e9, np.float32)
    p = lambda a: a.ctypes.data_as(ct.c_void_p)
    LIB.draw(w, h, ct.c_long(len(P)), p(P), p(I), p(B), p(Z))
    return I, B, Z


def camera(yaw, pitch=0.0):
    y, p = np.radians(yaw), np.radians(pitch)
    r = np.array([np.cos(y), 0, -np.sin(y)])
    f = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    return r, np.cross(f, r), f


S = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def tuck(v, male, cloth):
    """wardrobe_fit.gd, _shape: what the game does to every stored point between y 0.92 and 1.57 when a jacket is worn."""
    v = v.copy()
    m = (v[:, 1] >= 0.92) & (v[:, 1] < 1.57)
    x, y, z = v[m].T.astype(float)
    sg = np.sign(x)
    ax = np.abs(x)
    cx = 0.20 + (1.403 - y) * 0.423 if male else 0.167 + (1.403 - y) * 0.47
    arm = S(cx - 0.114, cx - 0.045, ax)
    chest = S(0.95, 1.14, y) * (1 - S(1.38, 1.51, y))
    neck = S(1.37, 1.49, y) * (1 - S(0.09, 0.21, ax))
    lerp = lambda a, b, t: a + (b - a) * t
    if cloth:
        x = x + sg * (arm * ((ax - cx) * 0.065 * S(0.94, 1.07, y)) + (1 - arm) * ax * 0.035)
        z = z + (z + 0.015) * (0.04 + 0.14 * neck)
        y = y + 0.019 * arm * S(1.32, 1.47, y)
    else:
        un = S(0.919, 1.004, y) * (1 - S(1.40, 1.495, y))
        sh = S(1.20, 1.40, y) * S(0.072, 0.15, ax) * (1 - S(1.44, 1.51, y))
        un = np.maximum(un, sh)
        y = y - 0.055 * sh
        x = x - sg * un * lerp(ax * 0.105, (ax - cx) * 0.52 + 0.023 * sh, arm)
        fr = S(0, 0.095, z) * (1 - S(0.045, 0.099, ax))
        z = lerp(z, -0.012, un * lerp(0.22 - fr * 0.14, 0.57, arm))
    v[m] = np.c_[x, y, z]
    return v


class Look:
    def __init__(s, path):
        s.path = path if os.path.exists(path) else f'{ROOT}/out/{path}'
        s.r = r = Rig(s.path)
        g = r.g
        sk = g.skins[0]
        s.bones = [r.name[j] for j in sk.joints] if hasattr(r, 'name') else r.bones
        s.idx = r.idx
        s.rest = {n: r.Q[r.idx[n]] for n in s.bones}
        s.parts = []
        blob = g.binary_blob()
        for node in g.nodes:
            if node.mesh is None:
                continue
            ib = acc(g, g.skins[node.skin].inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
            for m in g.meshes[node.mesh].primitives:
                a = m.attributes
                P, N, uv, J, W = [acc(g, getattr(a, k)) for k in ('POSITION', 'NORMAL', 'TEXCOORD_0', 'JOINTS_0', 'WEIGHTS_0')]
                F = acc(g, m.indices).reshape(-1, 3).astype(int)
                im = g.images[g.textures[g.materials[m.material].pbrMetallicRoughness.baseColorTexture.index].source]
                bv = g.bufferViews[im.bufferView]
                o = bv.byteOffset or 0
                tex = cv2.imdecode(np.frombuffer(blob[o : o + bv.byteLength], np.uint8), 1)[..., ::-1]
                s.parts.append(NS(name=node.name, P=P.astype(float), N=N, uv=uv, J=J.astype(int), W=W, F=F, tex=tex, ib=ib))

    def bones_at(s, clip, t, ual):
        r = s.r
        Q, T = r.Q.copy(), r.T.copy()
        if clip != 'rest':
            for n, q in game_pose(ual, s.bones, s.rest, clip, t).items():
                Q[s.idx[n]] = q
            k = s.idx['pelvis']
            T[k] = hips(ual, s.r.T[k], clip, t)
        M = r.fk(Q, T)
        return np.array([M[s.idx[n]] for n in s.bones])


class Clips(Rig):
    clip = functools.lru_cache(None)(Rig.clip)


def library(path=None):
    return Clips(path or f'{ROOT}/out/UAL1_Standard.glb')


def posed(looks, clip, t, ual, male=False, tucked=None):
    """[(part, points, normals)] of a pilot and what it wears."""
    tucked = len(looks) > 1 if tucked is None else tucked
    M = looks[0].bones_at(clip, t, ual)
    out = []
    for i, l in enumerate(looks):
        for p in l.parts:
            P = tuck(p.P, male, i > 0) if tucked and not p.name.startswith('hair') else p.P
            A = (M @ p.ib)[:, :3]
            B = np.einsum('ij,ijkl->ikl', p.W, A[p.J])
            out.append((p, np.einsum('ikl,il->ik', B[:, :, :3], P) + B[:, :, 3], np.einsum('ikl,il->ik', B[:, :, :3], p.N)))
    return out


def shoot(parts, yaw=0, pitch=5, c=(0, 0.92, 0), span=2.0, size=(400, 520), light=0.4, ss=2, bg=222, ids=False):
    w, h = size[0] * ss, size[1] * ss
    r, u, f = camera(yaw, pitch)
    k = h / span
    T = []
    own = []
    for i, (p, P, N) in enumerate(parts):
        X = P - np.array(c)
        T.append(np.stack([w / 2 + k * (X @ r), h / 2 - k * (X @ u), X @ f], 1)[p.F])
        own.append(np.full(len(p.F), i))
    I, B, _ = raster(np.concatenate(T), w, h)
    own = np.concatenate(own)
    n0 = np.r_[0, np.cumsum([len(p.F) for p, _, _ in parts])]
    who = np.where(I >= 0, own[np.maximum(I, 0)], -1)
    if ids:
        return who, np.where(I >= 0, I - n0[np.maximum(who, 0)], -1)
    img = np.full((h, w, 3), float(bg))
    L = 0.35 * r + 0.75 * np.array([0, 1, 0]) + 0.6 * f
    L /= np.linalg.norm(L)
    for i, (p, P, N) in enumerate(parts):
        m = who == i
        if not m.any():
            continue
        t = p.F[I[m] - n0[i]]
        b = B[m][:, :, None]
        q = (p.uv[t] * b).sum(1).astype(np.float32)
        n = (N[t] * b).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        col = (
            cv2.remap(
                p.tex,
                (q[:, 0] * p.tex.shape[1] - 0.5)[:, None],
                (q[:, 1] * p.tex.shape[0] - 0.5)[:, None],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(-1, 3)
            if m.sum() < 32000
            else sample(p.tex, q)
        )
        img[m] = np.clip(col * (1 - light + light * np.clip(n @ L * 0.6 + 0.4, 0, 1.0) * 1.25)[:, None], 0, 255)
    return cv2.resize(img.astype(np.float32), size, interpolation=cv2.INTER_AREA).astype(np.uint8)


def sample(tex, q):
    k = 30000
    return np.concatenate(
        [
            cv2.remap(
                tex,
                (q[i : i + k, 0] * tex.shape[1] - 0.5)[:, None],
                (q[i : i + k, 1] * tex.shape[0] - 0.5)[:, None],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).reshape(-1, 3)
            for i in range(0, len(q), k)
        ]
    )


if __name__ == '__main__':
    who = sys.argv[2].split('+')
    L = [Look(p) for p in who]
    ual = library(os.environ.get('UAL'))
    size = (int(os.environ.get('W', 400)), int(os.environ.get('H', 520)))
    R = []
    for spec in sys.argv[3:]:
        q = spec.split(',')
        clip, t = q[0].split('@')
        v = [float(x) for x in q[1:]]
        v += [0, 5, 0, 0.92, 0, 2.0][len(v) :]
        R.append(shoot(posed(L, clip, float(t), ual, 'male' in who[0]), v[0], v[1], v[2:5], v[5], size))
    n = int(os.environ.get('N', 6))
    R += [np.full_like(R[0], 222)] * (-len(R) % n if len(R) > n else 0)
    cv2.imwrite(sys.argv[1], np.vstack([np.hstack(R[i : i + n]) for i in range(0, len(R), n)])[..., ::-1])
