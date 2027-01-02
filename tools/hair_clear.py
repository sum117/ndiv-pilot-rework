"""Hair in the face, the ears or the clothes, at rest and with the head bent forward and turned to both sides. hair_clear.py PILOT WIG [model.glb bent.glb]
With the two models it also writes a copy with the clips `bend`, `turn_left` and `turn_right`, to look at with celview: 'room;bent.glb;0,0;0,1.58,0,.56;bend@0.05'. BEND=20 TURN=40 degrees"""

import sys, os, numpy as np, trimesh

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from scipy.spatial.transform import Rotation
from tools import hair_shape, project
from tools.raster import Body

BEND, TURN = float(os.environ.get('BEND', 20)), float(os.environ.get('TURN', 40))
POSES = {'bend': ('x', BEND), 'turn_left': ('y', TURN), 'turn_right': ('y', -TURN)}
DEEP = 0.002  # metres a point may lie in cloth before it counts


def depth(mesh, P, near):
    """How deep each point lies in an open surface (negative: how far outside), only for points closer than `near`."""
    c, d, i = trimesh.proximity.closest_point(mesh, P)
    s = ((c - P) * mesh.face_normals[i]).sum(1)
    return np.where(d < near, np.where(s > 0, d, -d), -d)


def main(pilot, wig):
    b = project.split(wig)[0]
    top, V, T = hair_shape.head(b, True)
    bare = hair_shape.skin(b)
    X, E = V[T], hair_shape.EAR
    ear = ((np.abs(X[..., 0]) > E['x']) & (X[..., 2] > E['z'][0]) & (X[..., 2] < E['z'][1]) & (X[..., 1] < top - E['down'])).any(1)
    ear = trimesh.Trimesh(V, T[ear], process=False)
    B = Body(pilot)
    Y = B.V[B.T][:, :, 1]
    still = B.d['W'][B.T, list(B.d['wb']).index('Head')].mean(1) < 0.5  # the chin turns with the hair
    cloth = {'clothes': trimesh.Trimesh(B.V, B.T[still & (Y.max(1) < top - 0.265) & (Y.min(1) > top - 0.7)], process=False)}
    if os.path.exists(f'work/trim/{pilot}.npz'):
        t = np.load(f'work/trim/{pilot}.npz')
        Y = t['P'][t['T']][:, :, 1]
        high = Y.min(1) > top - 0.5
        if high.any():
            cloth['trim'] = trimesh.Trimesh(t['P'], t['T'][high], process=False)
    h = np.load(f'{os.environ.get("HAIR", "work/hair")}/{wig}.npz')
    pivot = dict(zip(B.d['jn'], B.d['jp']))['Head']
    P = h['P'] + pivot - h['head']
    c = project.hair(wig)
    w = hair_shape.bones(c, h['P'], dict(zip(B.d['jn'], B.d['jp'])))['Head']
    views = [('at rest', P, np.eye(3))]
    for name, (axis, by) in POSES.items():
        R = Rotation.from_euler(axis, by, degrees=True).as_matrix()
        views.append((f'{name} {abs(by):g}', ((P - pivot) @ R.T + pivot) * w[:, None] + P * (1 - w)[:, None], R))
    for name, W, M in views:
        H = (W - pivot) @ M + pivot  # seen from the head
        q, f, e = hair_shape.around(top, H)
        off = np.linalg.norm(q, axis=1) - bare(f, e)
        x, y, z = np.abs(H[:, 0]), top - H[:, 1], H[:, 2]
        face = (y > 0.06) & (y < 0.25) & (z > 0.02)
        eye = (y > 0.09) & (y < 0.155) & (x < 0.062) & (z > 0.055)
        fringe = (y < 0.09) & (z > 0.05) & (x < 0.085)
        by = (x > E['x'] - 0.01) & (z > E['z'][0]) & (z < E['z'][1] + 0.01) & (y > E['down']) & (y < 0.23)
        print(f'{wig} on {pilot}, {name}')
        print(
            f'  over the crown {(H[:, 1].max() - top) * 1000:.0f} mm'
            + (f', fringe to forehead {np.median(off[fringe]) * 1000:.0f} mm (middle)' if fringe.any() else '')
        )
        print(
            f'  points in the face {(face & (off < -0.001)).sum()}, in front of the eyes {eye.sum()}, in the ears {(depth(ear, H[by], 0.01) > 0.001).sum() if by.any() else 0}'
        )
        for k, m in cloth.items():
            s = depth(m, W[W[:, 1] < top - 0.2], 0.03) if (W[:, 1] < top - 0.2).any() else np.array([-1.0])
            print(
                f'  points in the {k} {(s > DEEP).sum()}'
                + (f', deepest {s.max() * 1000:.0f} mm' if s.max() > DEEP else f', nearest {-s.max() * 1000:.0f} mm')
            )


def bent(src, dst):
    """A copy of a model with clips that bend and turn the head."""
    from pygltflib import GLTF2, Accessor, Animation, AnimationChannel, AnimationChannelTarget, AnimationSampler, BufferView

    g = GLTF2().load(src)
    up = {c: i for i, n in enumerate(g.nodes) for c in n.children or []}
    k = next(i for i, n in enumerate(g.nodes) if n.name == 'Head')
    turn = lambda i: Rotation.from_quat(g.nodes[i].rotation or [0, 0, 0, 1])
    above, i = Rotation.identity(), k
    while i in up:
        i = up[i]
        above = turn(i) * above
    blob = bytearray(g.binary_blob())

    def put(a, kind, **more):
        blob.extend(b'\0' * (-len(blob) % 4))
        g.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=a.nbytes))
        blob.extend(a.tobytes())
        g.accessors.append(Accessor(bufferView=len(g.bufferViews) - 1, componentType=5126, count=len(a), type=kind, **more))
        return len(g.accessors) - 1

    t = put(np.array([0, 0.1], np.float32), 'SCALAR', min=[0.0], max=[float(np.float32(0.1))])
    for name, (axis, by) in POSES.items():
        q = (above.inv() * Rotation.from_euler(axis, by, degrees=True) * above * turn(k)).as_quat()
        g.animations.append(
            Animation(
                name=name,
                samplers=[AnimationSampler(input=t, output=put(np.array([q, q], np.float32), 'VEC4'), interpolation='LINEAR')],
                channels=[AnimationChannel(sampler=0, target=AnimationChannelTarget(node=k, path='rotation'))],
            )
        )
    g.buffers[0].byteLength = len(blob)
    g.set_binary_blob(bytes(blob))
    g.save_binary(dst)


if __name__ == '__main__':
    main(*sys.argv[1:3])
    if len(sys.argv) > 4:
        bent(*sys.argv[3:5])
