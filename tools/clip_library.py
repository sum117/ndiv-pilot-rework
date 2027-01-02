"""Puts the fitted clips (tools/clip_fit.py) into copies of the game's libraries. clip_library.py CLIPS OUT        CLIPS/<pack>_<clip>.npz -> OUT/UAL1_Standard.glb, UAL2.glb, UAL_Hand.glb, UAL_Smoke.glb, UAL_Drill.glb, run_m.glb
Names stay as they are. The clips that nothing in the game plays stay in, unchanged: a later version of the game may ask for one."""

import sys, os, glob, shutil, json, struct, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.clip_pose import LIB, SRC, Lib, R, at, full, isfin, load, loc, prep

# The meme heads (Chad, Peepo and the others) stand on an old body of the game. It follows the turn of hips, chest and head in these files and takes the stoop of the pack's clips off by fixed angles (scripts/chibi_rig.gd).
# Our clips stand straight, so it would bend backwards. These bones, each between a parent and its child, lean hips, chest and head of every changed clip like the pack's, and keep arms and legs where they are.
# Only that body plays the clips on the skeleton in the file. A pilot has no such bones, and Godot leaves their tracks out
LEAN = {'hips': ('root', 'pelvis', 'pelvis'), 'chest': ('pelvis', 'spine_01', 'spine_03'), 'head': ('spine_03', 'neck_01', 'Head')} | {
    f'{k}_{s}': (p, f'{c}_{s}', None) for k, p, c in (('arm', 'spine_03', 'clavicle'), ('leg', 'pelvis', 'thigh')) for s in 'lr'
}
HELD = {'root': None, 'pelvis': 'pelvis', 'spine_03': 'spine_03'}  # which lean a parent has


def turns(u, q):
    """Each bone's turn in the room from its local ones (q: bone -> rotations; the rest pose for a bone that is not in it)."""
    n = max((len(x) for x in q.values()), default=1)
    G = {}
    for i in u.order:
        b, p = u.name[i], u.parent[i]
        x = q[b] if b in q else R.from_quat(np.repeat(u.Q[i][None], n, 0))
        G[b] = G[u.name[p]] * x if p >= 0 else x
    return G


def leans(u, old, T):
    """Turns of the LEAN bones over the clip T, so that the old body stands in it as it does in the pack's clip."""
    t = np.linspace(0, max(s[-1] for s, _ in old.values()), 60)
    pack = turns(u, {b: at(*v, t) for (b, c), v in old.items() if c == 'rotation'})
    ours, rest = turns(u, T.q), turns(u, {})
    W = {None: R.identity()}
    for b in ('pelvis', 'spine_03', 'Head'):
        a, z = [(G[b] * rest[b].inv()).apply([0, 1, 0]).mean(0) for G in (ours, pack)]
        a, z = a / np.linalg.norm(a), z / np.linalg.norm(z)
        x = np.cross(a, z)
        W[b] = R.from_rotvec(x / max(np.linalg.norm(x), 1e-9) * np.arctan2(np.linalg.norm(x), a @ z))
    return {k: ours[p].inv() * W[HELD[p]].inv() * W[w] * ours[p] for k, (p, _, w) in LEAN.items()}


def moving(x, rest):
    """Keys of a track. Godot's import drops the track of a bone that never leaves its rest pose; the bone would stay where the last clip left it."""
    x = x * R.from_rotvec([0.004, 0, 0]) if (rest.inv() * x).magnitude().max() < 0.002 else x
    q = x.as_quat()
    for i in range(1, len(q)):
        q[i] *= 1 if q[i] @ q[i - 1] >= 0 else -1
    return q


def save(path, g, blob):
    g['buffers'][0]['byteLength'] = len(blob)
    js = json.dumps(g, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    blob = bytes(blob) + b'\0' * (-len(blob) % 4)
    open(path, 'wb').write(
        struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(blob))
        + struct.pack('<II', len(js), 0x4E4F534A)
        + js
        + struct.pack('<II', len(blob), 0x4E4942)
        + blob
    )


def single(g, blob, clip, name):
    """The skeleton with one clip, without the mannequin."""
    a = json.loads(json.dumps(next(a for a in g['animations'] if a['name'] == clip))) | {'name': name}
    o = bytearray()
    A, B, seen = [], [], {}
    for s in a['samplers']:
        for c in ('input', 'output'):
            if s[c] not in seen:
                x = dict(g['accessors'][s[c]])
                v = g['bufferViews'][x['bufferView']]
                i = v.get('byteOffset', 0)
                B.append({'buffer': 0, 'byteOffset': len(o), 'byteLength': v['byteLength']})
                o += blob[i : i + v['byteLength']] + b'\0' * (-v['byteLength'] % 4)
                seen[s[c]] = len(A)
                A.append(x | {'bufferView': len(B) - 1})
            s[c] = seen[s[c]]
    nodes = [{k: v for k, v in n.items() if k not in ('mesh', 'skin')} for n in g['nodes']]
    return {
        'asset': g['asset'],
        'scene': g.get('scene', 0),
        'scenes': g['scenes'],
        'nodes': nodes,
        'animations': [a],
        'accessors': A,
        'bufferViews': B,
        'buffers': [{}],
    }, o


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

    lean = {}
    if k in ('ual', 'ual2'):  # (what the old body plays)
        for b, (p, c, _) in LEAN.items():
            lean[b] = len(g['nodes'])
            g['nodes'].append({'name': 'lean_' + b, 'children': [u.idx[c]]})
            kids = g['nodes'][u.idx[p]]['children']
            kids[kids.index(u.idx[c])] = lean[b]

    made = []
    for p in files:
        n = os.path.basename(p)[len(k) + 1 : -4]
        T = load(p)
        a = u.anim[full(u, n)]
        old = u.clip(a['name'])
        made.append(a['name'])
        a['channels'], a['samplers'] = [], []
        ti = add(T.t, 'SCALAR', True)

        def put(b, path, x, i=ti):
            a['samplers'].append({'input': i, 'output': add(x, 'VEC4' if path == 'rotation' else 'VEC3'), 'interpolation': 'LINEAR'})
            a['channels'].append({'sampler': len(a['samplers']) - 1, 'target': {'node': lean[b] if b in lean else u.idx[b], 'path': path}})

        for b in u.bones:
            if isfin(b):  # the fingers as they were, on their own times (the game's own models show them)
                if (b, 'rotation') in old:
                    s, x = old[(b, 'rotation')]
                    put(b, 'rotation', x, add(s * (T.t[-1] / max(s[-1], 1e-6)) if len(s) > 1 else s, 'SCALAR', True))
                continue
            if b == 'root' and (b, 'rotation') not in old:
                continue
            put(b, 'rotation', moving(T.q[b], loc(u, b)))
        if n.startswith('Idle_'):  # (ours all stand; the pack's leans on a rail in two of them)
            r = Lib(SRC + '/'.join(LIB['ual']))
            old = r.clip(full(r, 'Idle'))
        for b, x in leans(u, old, T).items() if lean else ():
            put(b, 'rotation', moving(x, R.identity()))
        put('pelvis', 'translation', T.p)
    if lean:  # (without these tracks a clip that stays the pack's would keep the lean of the one before it)
        still = {
            'input': add([0.0, 0.1], 'SCALAR', True),
            'output': add(moving(R.identity(2), R.identity()), 'VEC4'),
            'interpolation': 'LINEAR',
        }
        for a in g['animations']:
            for i in lean.values() if a['name'] not in made else ():
                a['samplers'].append(still)
                a['channels'].append({'sampler': len(a['samplers']) - 1, 'target': {'node': i, 'path': 'rotation'}})
    save(f'{out}/{f}', g, blob)
    if k == 'ual':
        # the men's run of the old body is a file of its own in the game
        save(f'{out}/run_m.glb', *single(g, blob, full(u, 'Jog_Fwd'), 'Run_M'))
    print(f, len(files), 'clips', len(blob) // 1024, 'KB')


if __name__ == '__main__':
    src, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    for k in LIB:
        fs = sorted(p for p in glob.glob(src + '/*.npz') if os.path.basename(p).startswith(k + '_'))
        write(k, fs, out)
    shutil.rmtree(out + '/dance', ignore_errors=True)
    shutil.copytree(src + '/dance', out + '/dance')
