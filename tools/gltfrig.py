"""Reads skeletons and clips from glTF files (no Blender)."""

import json, os, struct, sys, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scipy.spatial.transform import Rotation as R
from tools import project

KIT = project.KIT + 'assets/'
VANILLA = KIT + 'pilots/set4/'
UAL = KIT + 'quaternius/ual/UAL1_Standard.glb'
CT = {5126: np.float32, 5123: np.uint16, 5121: np.uint8, 5125: np.uint32, 5120: np.int8, 5122: np.int16}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
_GLB_CACHE = {}


def _wrap(v):
    if isinstance(v, dict):
        return _Obj(v)
    if isinstance(v, list):
        return [_wrap(x) for x in v]
    return v


class _Obj:
    """Lightweight attribute view over a glTF JSON dict (avoids pygltflib dataclass overhead on 130-clip libraries)."""

    __slots__ = ('_d', '_c')

    def __init__(s, d):
        object.__setattr__(s, '_d', d)
        object.__setattr__(s, '_c', {})

    def __getattr__(s, k):
        if k.startswith('__') and k.endswith('__'):
            raise AttributeError(k)
        c = object.__getattribute__(s, '_c')
        if k not in c:
            v = object.__getattribute__(s, '_d').get(k)
            c[k] = _wrap(v) if isinstance(v, (dict, list)) else v
        return c[k]


class _Gltf(_Obj):
    __slots__ = ('_blob',)

    def __init__(s, d, blob):
        super().__init__(d)
        object.__setattr__(s, '_blob', blob)

    def binary_blob(s):
        return object.__getattribute__(s, '_blob')


def _load_glb(path):
    rp = os.path.realpath(path)
    st = os.stat(rp)
    key = (rp, st.st_mtime_ns, st.st_size)
    hit = _GLB_CACHE.get(key)
    if hit is not None:
        return hit
    with open(rp, 'rb') as f:
        b = f.read()
    jn, _ = struct.unpack('<II', b[12:20])
    d = json.loads(b[20 : 20 + jn])
    off = 20 + jn
    if off + 8 <= len(b):
        bn, _ = struct.unpack('<II', b[off : off + 8])
        blob = b[off + 8 : off + 8 + bn]
    else:
        blob = b''
    res = (d, blob)
    _GLB_CACHE[key] = res
    return res


def acc(g, i):
    if isinstance(g, _Gltf):
        d = object.__getattribute__(g, '_d')
        a = d['accessors'][i]
        bv = d['bufferViews'][a['bufferView']]
        n = NC[a['type']]
        dt = np.dtype(CT[a['componentType']])
        off = (bv.get('byteOffset') or 0) + (a.get('byteOffset') or 0)
        st = bv.get('byteStride') or 0
        b = object.__getattribute__(g, '_blob')
        cnt = a['count']
    else:
        a = g.accessors[i]
        bv = g.bufferViews[a.bufferView]
        n = NC[a.type]
        dt = np.dtype(CT[a.componentType])
        off = (bv.byteOffset or 0) + (a.byteOffset or 0)
        st = bv.byteStride or 0
        b = g.binary_blob()
        cnt = a.count
    if st and st != n * dt.itemsize:
        return np.stack([np.frombuffer(b, dt, n, off + k * st) for k in range(cnt)])
    return np.frombuffer(b, dt, cnt * n, off).reshape(cnt, n)


class Rig:
    def __init__(s, path):
        d, blob = _load_glb(path)
        s._d = d
        s.g = _Gltf(d, blob)
        nodes = d.get('nodes', [])
        s.name = [n.get('name') for n in nodes]
        s.parent = [-1] * len(nodes)
        for i, n in enumerate(nodes):
            for c in n.get('children') or ():
                s.parent[c] = i
        s.joints = list(d['skins'][0]['joints'])
        s.bones = [nodes[j].get('name') for j in s.joints]
        s.idx = {nodes[j].get('name'): j for j in s.joints}
        s.T = np.array([n.get('translation') or [0, 0, 0] for n in nodes], float)
        s.Q = np.array([n.get('rotation') or [0, 0, 0, 1] for n in nodes], float)
        s.S = np.array([n.get('scale') or [1, 1, 1] for n in nodes], float)
        s._name_idx = {n: i for i, n in enumerate(s.name)}
        s._anims = {a.get('name'): a for a in d.get('animations', ())}
        s._clips = {}
        s.order = []

        def go(i):
            s.order.append(i)
            for c in nodes[i].get('children') or ():
                go(c)

        for r in d['scenes'][d.get('scene') or 0]['nodes']:
            go(r)

    def fk(s, Q=None, T=None):
        Q = s.Q if Q is None else Q
        T = s.T if T is None else T
        M = [None] * len(s.name)
        mats = R.from_quat(Q).as_matrix()
        for i in s.order:
            m = np.eye(4)
            m[:3, :3] = mats[i] * s.S[i]
            m[:3, 3] = T[i]
            M[i] = m if s.parent[i] < 0 else M[s.parent[i]] @ m
        return M

    def clip(s, name):
        hit = s._clips.get(name)
        if hit is not None:
            return hit
        a = s._anims[name]
        samplers = a['samplers']
        res = {
            (s.name[c['target']['node']], c['target']['path']): (
                acc(s.g, samplers[c['sampler']]['input'])[:, 0],
                acc(s.g, samplers[c['sampler']]['output']),
            )
            for c in a['channels']
        }
        s._clips[name] = res
        return res

    def pose(s, name, t):
        Q, T = s.Q.copy(), s.T.copy()
        I = s._name_idx
        for (b, p), (k, v) in s.clip(name).items():
            i = I[b]
            j = np.clip(np.searchsorted(k, t) - 1, 0, max(0, len(k) - 2))
            f = 0 if len(k) < 2 else np.clip((t - k[j]) / (k[j + 1] - k[j]), 0, 1)
            a = v[j]
            c = v[min(j + 1, len(k) - 1)]
            if p == 'rotation':
                c = c if a @ c >= 0 else -c
                q = a * (1 - f) + c * f
                Q[i] = q / np.linalg.norm(q)
            elif p == 'translation':
                T[i] = a * (1 - f) + c * f
        return Q, T
