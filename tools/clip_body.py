"""The finished pilots as the game reads them (out/*.glb), posed by bone matrices. Shared by clipcheck.py and clip_fit.py."""

import sys, numpy as np, igl, scipy.sparse as sp

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.gltfrig import Rig, acc
from tools.project import ROOT

FIN = ('thumb', 'index', 'middle', 'ring', 'pinky')
SIDES = ('_l', '_r')
part = lambda n: 'hand' if n.startswith('hand') or n.split('_')[0] in FIN else n.split('_')[0]


class Figure:
    """Everything but the hair. V and W are in the skeleton's rest space; each mesh goes through its own skin."""

    def __init__(s, path, hair=False):
        s.r = r = Rig(path)
        g = r.g
        s.names = r.bones
        s.n = len(s.names)
        s.col = {b: i for i, b in enumerate(s.names)}
        s.parent = [s.col.get(r.name[r.parent[j]] if r.parent[j] >= 0 else '', -1) for j in r.joints]
        M = r.fk()
        s.rest = np.stack([M[j] for j in r.joints])
        s.shear = np.tile(np.eye(4), (s.n, 1, 1))
        P, F, W = [], [], []
        s._c_parts = []
        n = 0
        for nd in g.nodes:
            if nd.mesh is None or nd.skin is None or (not hair and 'hair' in (nd.name or '')):
                continue
            k = g.skins[nd.skin]
            ibm = acc(g, k.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
            jn = [s.col[g.nodes[j].name] for j in k.joints]
            for q in g.meshes[nd.mesh].primitives:
                a = q.attributes
                p = np.c_[acc(g, a.POSITION).astype(float), np.ones(g.accessors[a.POSITION].count)]
                D = np.zeros((len(p), s.n))
                X = np.zeros((len(p), 3))
                tot = 0
                for J, U in ((a.JOINTS_0, a.WEIGHTS_0), (getattr(a, 'JOINTS_1', None), getattr(a, 'WEIGHTS_1', None))):
                    if J is None:
                        continue
                    j = acc(g, J).astype(int)
                    w = acc(g, U).astype(float)
                    w = w / (1 if g.accessors[U].componentType == 5126 else np.iinfo(acc(g, U).dtype).max)
                    for c in range(4):
                        np.add.at(D, (np.arange(len(p)), np.array(jn)[j[:, c]]), w[:, c])
                D /= D.sum(1, keepdims=True)
                A = np.zeros((s.n, 4, 4))
                for c, b in enumerate(jn):
                    A[b] = s.rest[b] @ ibm[c]
                if not P:
                    s.shear = A @ np.linalg.inv(A[s.col['Head']])  # the helper bones of tools/joints.py bend with a shear
                P.append(np.einsum('ij,jkl,il->ik', D, A[:, :3], p))
                W.append(D)
                F.append(acc(g, q.indices).reshape(-1, 3).astype(int) + n)
                s._c_parts.append((q, F[-1] - n))
                n += len(p)
        s.V = np.concatenate(P)
        s.W = np.concatenate(W)
        s.F = np.concatenate(F)
        u, i = np.unique(np.round(s.V, 5), axis=0, return_inverse=True)
        i = i.ravel()
        m = np.zeros((len(u), s.n))
        np.add.at(m, i, s.W)
        c = np.bincount(i)[:, None]
        s.V, s.W, s.F = u, m / c, i[s.F]
        ok = (s.F[:, 0] != s.F[:, 1]) & (s.F[:, 1] != s.F[:, 2]) & (s.F[:, 0] != s.F[:, 2])
        s.F = s.F[ok]
        s._c_ok = ok
        s._C = None
        s._part_cache = {}
        s.inv = np.linalg.inv(s.rest) @ s.shear
        s.Ws = sp.csr_matrix(s.W)
        s.Vh = np.c_[s.V, np.ones(len(s.V))]
        s.top = np.array([part(b) for b in s.names])[s.W.argmax(1)]
        s.topb = np.array(s.names)[s.W.argmax(1)]
        s.side = np.array(['_l' if b.endswith('_l') else '_r' if b.endswith('_r') else '' for b in s.names])[s.W.argmax(1)]
        t = np.isin(s.top, ('pelvis', 'spine', 'thigh', 'calf', 'neck'))
        s.trunk = s.F[t[s.F].all(1)]
        s.sole = np.flatnonzero(np.isin(s.top, ('foot', 'ball')) & (s.V[:, 1] < 0.03))

    @property
    def C(s):
        if s._C is None:
            g = s.r.g
            s._C = np.concatenate([s.colour(g, q, f) for q, f in s._c_parts])[s._c_ok]
        return s._C

    def colour(s, g, q, F):
        """The picture's colour in the middle of each triangle (for clip_sheet.py)."""
        import cv2

        try:
            i = g.textures[g.materials[q.material].pbrMetallicRoughness.baseColorTexture.index].source
            v = g.bufferViews[g.images[i].bufferView]
            if i not in s.__dict__.setdefault('pic', {}):
                s.pic[i] = cv2.imdecode(
                    np.frombuffer(g.binary_blob()[v.byteOffset or 0 : (v.byteOffset or 0) + v.byteLength], np.uint8), cv2.IMREAD_COLOR
                )
            m = s.pic[i]
            uv = acc(g, q.attributes.TEXCOORD_0)[F].mean(1) % 1
            return m[
                np.minimum((uv[:, 1] * m.shape[0]).astype(int), m.shape[0] - 1),
                np.minimum((uv[:, 0] * m.shape[1]).astype(int), m.shape[1] - 1),
            ].astype(float)
        except Exception:
            return np.full((len(F), 3), 150.0)

    def skin(s, G):
        """G: every bone's place in the skeleton (n,3,4)."""
        return s.part(np.einsum('nij,njk->nik', G, s.inv))

    def part(s, A, i=None):
        """A: every bone's turn and move from the rest pose. i: only these points."""
        if i is None:
            W, V = s.Ws, s.Vh
        else:
            k = id(i)
            cached = s._part_cache.get(k)
            if cached is None or cached[0] is not i:
                cached = (i, s.Ws[i], s.Vh[i])
                s._part_cache[k] = cached
            _, W, V = cached
        return ((W @ A.reshape(-1, 12)).reshape(-1, 3, 4) * V[:, None]).sum(2)


def inside(P, F, Q):
    """How deep each point of Q is in the body (m, positive inside), and the nearest place on it. The body is open at the arms and the skirt's hem: winding numbers decide."""
    P = np.asfortranarray(P, float)
    F = np.asfortranarray(F, np.int64)
    Q = np.asfortranarray(Q, float)
    w = igl.fast_winding_number(P, F, Q)
    d2, i, c = igl.point_mesh_squared_distance(Q, P, F)
    d = np.sqrt(d2)
    return np.where(w > 0.5, d, -d), c, i


class Wall:
    """A posed surface that many points are asked about: closest place, depth (positive inside) by the smoothed normal there. Quick, for thin gaps; inside() decides by winding numbers."""

    def __init__(s, P, F, rim=None):
        s.rim = rim
        s.P = np.asfortranarray(P)
        s.F = np.asfortranarray(F, np.int64)
        s.tree = igl.AABB()
        s.tree.init(s.P, s.F)
        a, b, e = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
        s._a = a
        s._v0 = b - a
        s._v1 = e - a
        s._d00 = (s._v0 * s._v0).sum(1)
        s._d01 = (s._v0 * s._v1).sum(1)
        s._d11 = (s._v1 * s._v1).sum(1)
        s._inv_q = 1.0 / (s._d00 * s._d11 - s._d01 * s._d01 + 1e-18)
        n = np.cross(s._v0, s._v1)
        s.vn = np.zeros_like(P)
        [np.add.at(s.vn, F[:, k], n) for k in range(3)]
        s.vn /= np.linalg.norm(s.vn, axis=1, keepdims=True) + 1e-12

    def __call__(s, Q):
        d, i, c = s.tree.squared_distance(s.P, s.F, np.asfortranarray(Q))
        T = s.F[i]
        v0, v1, v2 = s._v0[i], s._v1[i], c - s._a[i]
        d00, d01, d11 = s._d00[i], s._d01[i], s._d11[i]
        d20 = (v2 * v0).sum(1)
        d21 = (v2 * v1).sum(1)
        inv_q = s._inv_q[i]
        v = (d11 * d20 - d01 * d21) * inv_q
        w = (d00 * d21 - d01 * d20) * inv_q
        n = (1 - v - w)[:, None] * s.vn[T[:, 0]] + v[:, None] * s.vn[T[:, 1]] + w[:, None] * s.vn[T[:, 2]]
        d = np.sqrt(d)
        d = np.where(((Q - c) * n).sum(1) < 0, d, -d)
        return np.where(s.rim[i], -1.0, d) if s.rim is not None else d, c  # (-1: nothing near but an open edge)


def rim(F):
    """Which triangles touch an open edge: a point that is nearest to one of them is past the edge, not in the body."""
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    u, n = np.unique(e, axis=0, return_counts=True)
    b = np.zeros(F.max() + 1, bool)
    b[u[n == 1].ravel()] = True
    return b[F].any(1)
