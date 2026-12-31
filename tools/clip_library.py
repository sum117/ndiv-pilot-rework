"""Puts the fitted clips (tools/clip_fit.py) into copies of the game's libraries. clip_library.py CLIPS OUT        CLIPS/<pack>_<clip>.npz -> OUT/UAL1_Standard.glb, UAL2.glb, UAL_Hand.glb, UAL_Smoke.glb, UAL_Drill.glb
Names stay as they are. The clips that nothing in the game plays stay in, unchanged: a later version of the game may ask for one."""

import sys, os, glob, shutil, json, struct, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.clip_pose import LIB, SRC, Lib, R, full, isfin, load, loc, prep


def write(k, files, out):
    d, f = LIB[k]
    u = prep(Lib(SRC + f'{d}/{f}'))
    g = u.g
    blob = bytearray(u.blob)

    def add(a, typ, mm=False):
        a = np.asarray(a, np.float32)
        blob.extend(b'\0' * (-len(blob) % 4))
        g['bufferViews'].append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': a.nbytes})
        blob.extend(a.tobytes())
        g['accessors'].append(
            {
                'bufferView': len(g['bufferViews']) - 1,
                'componentType': 5126,
                'count': len(a),
                'type': typ,
                **({'min': [float(a.min())], 'max': [float(a.max())]} if mm else {}),
            }
        )
        return len(g['accessors']) - 1

    for p in files:
        n = os.path.basename(p)[len(k) + 1 : -4]
        T = load(p)
        a = u.anim[full(u, n)]
        old = u.clip(a['name'])
        a['channels'], a['samplers'] = [], []
        ti = add(T.t, 'SCALAR', True)

        def put(b, path, x, i=ti):
            a['samplers'].append({'input': i, 'output': add(x, 'VEC4' if path == 'rotation' else 'VEC3'), 'interpolation': 'LINEAR'})
            a['channels'].append({'sampler': len(a['samplers']) - 1, 'target': {'node': u.idx[b], 'path': path}})

        for b in u.bones:
            if isfin(b):  # the fingers as they were, on their own times (the game's own models show them)
                if (b, 'rotation') in old:
                    s, x = old[(b, 'rotation')]
                    put(b, 'rotation', x, add(s * (T.t[-1] / max(s[-1], 1e-6)) if len(s) > 1 else s, 'SCALAR', True))
                continue
            if b == 'root' and (b, 'rotation') not in old:
                continue
            x = T.q[b]
            x = x * R.from_rotvec([0.004, 0, 0]) if (loc(u, b).inv() * x).magnitude().max() < 0.002 else x
            q = (
                x.as_quat()
            )  # (Godot's import drops the track of a bone that never leaves its rest pose; the bone would stay where the last clip left it)
            for i in range(1, len(q)):
                q[i] *= 1 if q[i] @ q[i - 1] >= 0 else -1
            put(b, 'rotation', q)
        put('pelvis', 'translation', T.p)
    g['buffers'][0]['byteLength'] = len(blob)
    js = json.dumps(g, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    blob.extend(b'\0' * (-len(blob) % 4))
    open(f'{out}/{f}', 'wb').write(
        struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(blob))
        + struct.pack('<II', len(js), 0x4E4F534A)
        + js
        + struct.pack('<II', len(blob), 0x4E4942)
        + bytes(blob)
    )
    print(f, len(files), 'clips', len(blob) // 1024, 'KB')


if __name__ == '__main__':
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    for k in LIB:
        fs = sorted(p for p in glob.glob(src + '/*.npz') if os.path.basename(p).startswith(k + '_'))
        write(k, fs, out)
    shutil.rmtree(out + '/dance', ignore_errors=True)
    shutil.copytree(src + '/dance', out + '/dance')
