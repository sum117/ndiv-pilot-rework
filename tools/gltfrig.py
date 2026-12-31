"""Reads skeletons and clips from glTF files (no Blender)."""

import os, sys, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation as R
from tools import project

KIT = project.KIT + 'assets/'
VANILLA = KIT + 'pilots/set4/'
UAL = KIT + 'quaternius/ual/UAL1_Standard.glb'
CT = {5126: np.float32, 5123: np.uint16, 5121: np.uint8, 5125: np.uint32, 5120: np.int8, 5122: np.int16}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def acc(g, i):
    a = g.accessors[i]
    bv = g.bufferViews[a.bufferView]
    n = NC[a.type]
    dt = np.dtype(CT[a.componentType])
    off = (bv.byteOffset or 0) + (a.byteOffset or 0)
    st = bv.byteStride or 0
    b = g.binary_blob()
    if st and st != n * dt.itemsize:
        return np.stack([np.frombuffer(b, dt, n, off + k * st) for k in range(a.count)])
    return np.frombuffer(b, dt, a.count * n, off).reshape(a.count, n)


class Rig:
    def __init__(s, path):
        s.g = g = GLTF2().load(path)
        s.name = [n.name for n in g.nodes]
        s.parent = [-1] * len(g.nodes)
        for i, n in enumerate(g.nodes):
            for c in n.children or []:
                s.parent[c] = i
        s.joints = g.skins[0].joints
        s.bones = [g.nodes[j].name for j in s.joints]
        s.idx = {g.nodes[j].name: j for j in s.joints}
        s.T = np.array([n.translation or [0, 0, 0] for n in g.nodes], float)
        s.Q = np.array([n.rotation or [0, 0, 0, 1] for n in g.nodes], float)
        s.S = np.array([n.scale or [1, 1, 1] for n in g.nodes], float)
        s.order = []

        def go(i):
            s.order.append(i)
            [go(c) for c in g.nodes[i].children or []]

        for r in g.scenes[g.scene or 0].nodes:
            go(r)

    def fk(s, Q=None, T=None):
        Q = s.Q if Q is None else Q
        T = s.T if T is None else T
        M = [None] * len(s.name)
        for i in s.order:
            m = np.eye(4)
            m[:3, :3] = R.from_quat(Q[i]).as_matrix() * s.S[i]
            m[:3, 3] = T[i]
            M[i] = m if s.parent[i] < 0 else M[s.parent[i]] @ m
        return M

    def clip(s, name):
        a = next(a for a in s.g.animations if a.name == name)
        return {
            (s.name[c.target.node], c.target.path): (acc(s.g, a.samplers[c.sampler].input)[:, 0], acc(s.g, a.samplers[c.sampler].output))
            for c in a.channels
        }

    def pose(s, name, t):
        Q, T = s.Q.copy(), s.T.copy()
        I = {n: i for i, n in enumerate(s.name)}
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
