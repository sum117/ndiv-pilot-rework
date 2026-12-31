"""Writes one finished pilot in the game's layout. export_glb.py female_casual out.glb [female_hair_ponytail] [cap]   (cap: the wig without its tail, for under a hat)"""

import sys, io, json, numpy as np, cv2

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from pygltflib import *
from tools.round_off import crease
from tools.raster import Body
from tools.rig import *
from tools.armpit import shade
from tools import project, joints

HIDDEN = 'innerarm_l', 'innerarm_r', 'armpit_l', 'armpit_r'  # what goes out of sight under a jacket, see hideaway() in tools/rig.py


class Bin:
    def __init__(s):
        s.b = bytearray()
        s.g = GLTF2(asset=Asset(version='2.0', generator='ndiv-pilots'))
        s.g.scenes = [Scene(nodes=[0], name='Scene')]
        s.g.scene = 0

    def view(s, data, target=None):
        while len(s.b) % 4:
            s.b.append(0)
        s.g.bufferViews.append(BufferView(buffer=0, byteOffset=len(s.b), byteLength=len(data), target=target))
        s.b += data
        return len(s.g.bufferViews) - 1

    def acc(s, a, typ, target=None, mm=False):
        a = np.ascontiguousarray(a)
        ct = {'float32': 5126, 'uint16': 5123, 'uint8': 5121, 'uint32': 5125}[a.dtype.name]
        f = a.reshape(len(a), -1)
        s.g.accessors.append(
            Accessor(
                bufferView=s.view(a.tobytes(), target),
                componentType=ct,
                count=len(a),
                type=typ,
                min=[float(x) for x in f.min(0)] if mm else None,
                max=[float(x) for x in f.max(0)] if mm else None,
            )
        )
        return len(s.g.accessors) - 1

    def image(s, img, name, jpg=0):
        ok, p = (
            cv2.imencode(
                '.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, jpg, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
            )
            if jpg
            else cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        )
        s.g.images.append(Image(bufferView=s.view(p.tobytes()), mimeType='image/jpeg' if jpg else 'image/png', name=name))
        s.g.textures.append(Texture(source=len(s.g.images) - 1, sampler=0))
        return len(s.g.textures) - 1

    def material(s, name, albedo, mr, normal=None, jpg=0):
        n = normal if normal is not None else np.full((8, 8, 3), (255, 128, 128), np.uint8)
        s.g.materials.append(
            Material(
                name=name,
                doubleSided=True,
                alphaMode='OPAQUE',
                normalTexture=NormalMaterialTexture(index=s.image(n, name + '_normal')),
                pbrMetallicRoughness=PbrMetallicRoughness(
                    baseColorTexture=TextureInfo(index=s.image(albedo, name + '_albedo', jpg)),
                    metallicRoughnessTexture=TextureInfo(index=s.image(mr, name + '_mr')),
                    metallicFactor=1.0,
                    roughnessFactor=1.0,
                ),
            )
        )
        return len(s.g.materials) - 1

    def mesh(s, name, P, N, UV, Jn, W, I, mat):
        A = Attributes(
            POSITION=s.acc(P.astype(np.float32), 'VEC3', 34962, True),
            NORMAL=s.acc(N.astype(np.float32), 'VEC3', 34962),
            TEXCOORD_0=s.acc(UV.astype(np.float32), 'VEC2', 34962),
            JOINTS_0=s.acc(Jn.astype(np.uint8), 'VEC4', 34962),
            WEIGHTS_0=s.acc(W.astype(np.float32), 'VEC4', 34962),
        )
        s.g.meshes.append(
            Mesh(name=name, primitives=[Primitive(attributes=A, indices=s.acc(I.astype(np.uint32).ravel(), 'SCALAR', 34963), material=mat)])
        )
        return len(s.g.meshes) - 1


def corner_normals(V, T, thr):
    """One normal per triangle corner. Faces that meet at less than thr degrees are smoothed together."""
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    fn = np.cross(e1, e2)
    ar = np.linalg.norm(fn, axis=1, keepdims=True)
    fu = fn / (ar + 1e-12)
    ang = np.zeros(T.shape)
    for k in range(3):
        a, b = V[T[:, (k + 1) % 3]] - V[T[:, k]], V[T[:, (k + 2) % 3]] - V[T[:, k]]
        ang[:, k] = np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12), -1, 1))
    at = [[] for _ in V]
    for f, t in enumerate(T):
        for k in range(3):
            at[t[k]].append((f, k))
    out = np.zeros((*T.shape, 3))
    for l in at:
        if not l:
            continue
        f = np.array([x[0] for x in l])
        k = np.array([x[1] for x in l])
        U = fu[f]
        w = (ang[f, k] * np.sqrt(ar[f, 0] + 1e-12))[:, None]
        same = (U @ U.T) > np.cos(np.radians(thr[f]))[:, None]
        n = same @ (U * w)
        out[f, k] = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    return out


def plain_face(V, T, N, hd, q):
    """The head shades like one plain egg: every normal on it becomes the mean of those around it, so that light falls on a face in one clean border and models no cheeks, sockets or lips."""
    from scipy.spatial import cKDTree

    v = np.unique(T[hd])
    vn = np.zeros_like(V)
    np.add.at(vn, T[hd].ravel(), N[hd].reshape(-1, 3))
    vn = vn[v] / (np.linalg.norm(vn[v], axis=1, keepdims=True) + 1e-9)
    d, i = cKDTree(V[v]).query(V[v], k=min(400, len(v)), distance_upper_bound=3 * q['within'])
    w = np.where(np.isfinite(d), np.exp(-((np.where(np.isfinite(d), d, 0) / q['within']) ** 2)), 0)
    i = np.where(i < len(v), i, 0)
    m = (vn[i] * w[:, :, None]).sum(1)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    at = np.zeros(len(V), int)
    at[v] = np.arange(len(v))
    N = N.copy()
    n = N[hd] * (1 - q['share']) + m[at[T[hd]]] * q['share']
    N[hd] = n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9)
    return N


def weld(P, N, UV, X):
    key = np.c_[np.round(P, 6), np.round(N, 3), np.round(UV, 6)]
    _, i, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return i, inv.ravel()


def top4(W):
    o = np.argsort(-W, 1)[:, :4]
    w = np.take_along_axis(W, o, 1)
    o = np.where(w > 0, o, 0)
    return o, w / w.sum(1, keepdims=True)


def covered(b, V, hairP, hairI, centre):
    """Scalp triangles that the wig hides on every side. They are left out, so nothing can poke through."""
    import trimesh

    v = np.nonzero(b.d['ishead'])[0]
    D = V[v] - centre
    r = np.linalg.norm(D, axis=1)
    D /= r[:, None]
    m = trimesh.Trimesh(hairP, hairI, process=False)
    loc, ri, _ = m.ray.intersects_location(np.tile(centre, (len(v), 1)), D, multiple_hits=True)
    far = np.zeros(len(v))
    np.maximum.at(far, ri, np.linalg.norm(loc - centre, axis=1))
    hid = np.zeros(len(V), bool)
    hid[v] = (far > r + 0.001) & (far < r + 0.05) & (V[v][:, 1] > 1.60)
    hd = b.d['isheadF'][b.TF]
    f = hid[b.T].all(1) & hd
    open_ = np.unique(b.T[hd & ~hid[b.T].all(1)])
    return f & ~np.isin(b.T, open_).any(1)


def hair_piece(hair, cap):
    """The wig without loose slivers. With cap, only its largest part: no tail, no band."""
    import trimesh

    h = np.load(f'work/hair/{hair}.npz')
    h = {k: h[k] for k in h.files}
    _, inv = np.unique(np.round(h['P'], 5), axis=0, return_inverse=True)
    m = trimesh.Trimesh(np.zeros((inv.max() + 1, 3)), inv.ravel()[h['I']], process=False)
    parts = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(h['I'])))
    parts = [max(parts, key=len)] if cap else [c for c in parts if np.ptp(h['P'][h['I'][c]].reshape(-1, 3), 0).max() > 0.03]
    u, ix = np.unique(h['I'][np.sort(np.concatenate(parts))], return_inverse=True)
    h.update(P=h['P'][u], N=h['N'][u], UV=h['UV'][u], I=ix.reshape(-1, 3))
    return h


def export(name, out, hair=None, cap=None):
    b = Body(name)
    r = PilotRig(name)
    V, W = weights(name, r)
    B = Bin()
    g = B.g
    g.samplers = [Sampler(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)]
    lab = b.d['lab'][b.TF]
    hd = b.d['isheadF'][b.TF]
    thr = crease(r.outfit)(lab, hd)
    N = plain_face(V, b.T, corner_normals(V, b.T, thr), hd, r.cfg.get('plain_face', {'within': 0.03, 'share': 0.9}))
    keep = np.linalg.norm(N, axis=2).min(1) > 0.5  # (a face without area has no normal, and a shader makes broken pixels of it)
    if 'armpit_light' in r.outfit:
        N = shade(r, V, W, b.T, N, corner_normals, r.outfit['armpit_light'])
    if hair:
        h = hair_piece(hair, cap)
        off = r.j['Head'] - h['head']
        keep &= ~covered(b, V, h['P'] + off, h['I'], r.j['Head'] + [0, 0.14, 0.012])

    def part(m):
        T = b.T[m]
        P = V[T].reshape(-1, 3)
        Nn = N[m].reshape(-1, 3)
        UV = b.UV[m].reshape(-1, 2) * [1, -1] + [0, 1]
        Wc = W[T].reshape(-1, W.shape[1])
        i, inv = weld(P, Nn, UV, Wc)
        return (P[i], Nn[i], UV[i], *top4(Wc[i]), inv.reshape(-1, 3))

    alb = cv2.imread(f'work/look/atlas_{name}.png')
    mr = cv2.imread(f'work/look/mr_{name}.png')
    mat = B.material('pilot_body', alb, mr)
    tris = int(keep.sum())
    down, low, stay = stored_low(r.cfg, V, W, r.names)
    hides = []
    free = keep.copy()
    real = W
    W, names, on, shear = joints.helpers(r, V, W)
    for arm, sg in ((True, 1), (True, -1), (False, 1), (False, -1)):
        m, P_, D, M = hideaway(r.cfg, V, real, r.names, sg, arm)
        f = free & m[b.T].all(1)
        hides.append((f, P_, D, M))
        free &= ~f
    up = free & low[b.T].any(1)
    body = B.mesh('pilot_body', *part(keep & ~up & ~np.any([x[0] for x in hides], 0)), mat)
    q = part(up)
    trunk = B.mesh('pilot_trunk', q[0] - [0, down, 0], *q[1:], mat)
    meshes = [('output_unwrapped', body), ('trunk', trunk)]
    for n_, (f, P_, D, M) in zip(HIDDEN, hides):
        T_ = b.T[f]
        Wc = W[T_].reshape(-1, W.shape[1])
        i, inv = weld(P_[T_].reshape(-1, 3), N[f].reshape(-1, 3) @ D.T, b.UV[f].reshape(-1, 2) * [1, -1] + [0, 1], Wc)
        meshes.append(
            (
                n_,
                B.mesh(
                    n_,
                    P_[T_].reshape(-1, 3)[i],
                    (N[f].reshape(-1, 3) @ D.T)[i],
                    (b.UV[f].reshape(-1, 2) * [1, -1] + [0, 1])[i],
                    *top4(Wc[i]),
                    inv.reshape(-1, 3),
                    mat,
                ),
            )
        )
    if hair:
        # The lobby paints hair roots on the first mesh that reaches above y 1.67, which is this pilot's forehead. The crown under the wig comes first, so the roots land there.
        crown = ~keep & (V[b.T][:, :, 1].min(1) > 1.76)
        meshes.insert(0, ('crown', B.mesh('crown', *part(crown), mat)))
        tris += int(crown.sum())
        P = h['P'] + off
        J = np.zeros((len(P), 4))
        J[:, 0] = r.names.index('Head')
        Wh = np.zeros((len(P), 4))
        Wh[:, 0] = 1
        hm = B.material('hair', cv2.imread(f'work/look/{hair}.png'), np.full((8, 8, 3), (0, 204, 128), np.uint8))
        meshes.append(('hair_mesh', B.mesh('hair_mesh', P, h['N'], h['UV'], J, Wh, h['I'], hm)))
        tris += len(h['I'])
    n0 = 1 + len(meshes)
    idx = {k: n0 + i for i, k in enumerate(names)}
    kids = {k: [idx[c] for c in r.names if r.parent[c] == k] + [idx[h] for h, b_ in on.items() if b_ == k] for k in r.names}
    g.nodes = (
        [Node(name='Armature', children=[1 + i for i in range(len(meshes))] + [idx['root']])]
        + [Node(name=n, mesh=m, skin={'trunk': 1, **{k: 2 + i for i, k in enumerate(HIDDEN)}}.get(n, 0)) for n, m in meshes]
        + [
            Node(name=k, translation=[float(x) for x in r.T[k]], rotation=[float(x) for x in r.Q[k]], children=kids[k] or None)
            for k in r.names
        ]
        + [Node(name=k, translation=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0, 1.0]) for k in on]
    )
    rest = r.world()
    g.skins = [
        Skin(name='Armature', joints=[idx[k] for k in names], inverseBindMatrices=B.acc(i.reshape(-1, 16), 'MAT4'))
        for i in (
            binds(rest, names, np.eye(4), on, shear),
            low_binds(rest, names, down, on, shear),
            *[binds(rest, names, M, on, shear) for _, _, _, M in hides],
        )
    ]
    tm = B.acc(np.array([0, 1 / 6], np.float32), 'SCALAR', None, True)
    for clip, q in r.grips().items():
        A = Animation(name=clip, channels=[], samplers=[])
        for k in r.names:
            for path, val, ty in (('translation', r.T[k], 'VEC3'), ('rotation', q.get(k, r.Q[k]), 'VEC4'), ('scale', np.ones(3), 'VEC3')):
                A.samplers.append(
                    AnimationSampler(input=tm, output=B.acc(np.repeat(np.asarray(val, np.float32)[None], 2, 0), ty), interpolation='LINEAR')
                )
                A.channels.append(AnimationChannel(sampler=len(A.samplers) - 1, target=AnimationChannelTarget(node=idx[k], path=path)))
        g.animations.append(A)
    g.buffers = [Buffer(byteLength=len(B.b))]
    g.set_binary_blob(bytes(B.b))
    g.save_binary(out)
    print(out, 'triangles', tris)


if __name__ == '__main__':
    export(*sys.argv[1:5])
