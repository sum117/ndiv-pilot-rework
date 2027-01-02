#!/usr/bin/env python3
"""From the Tripo meshes and drawings of every body in pilots/ to the finished mod. Only what changed is built again.
build.py            everything
build.py TARGET     one target, for example work/look/atlas_male_casual.png (build.py -t targets lists them)"""

import os, sys, glob, json, subprocess, fcntl
from tools import project

os.chdir(project.ROOT)
out = []
T = lambda *n: ' '.join(f'tools/{k}.py' for k in n)


def rule(name, cmd, pool=None):
    out.append(
        f"rule {name}\n  command = python3 tools/keep_date.py $out '{cmd}'\n  restat = 1\n"
        + f'  description = {name} $in_name\n'
        + (f'  pool = {pool}\n' if pool else '')
    )


def edge(rule, outs, ins, deps='', arg='', name=''):
    out.append(f'build {outs}: {rule} {ins} | {deps}\n  arg = {arg}\n  in_name = {name or arg}\n')


def _cpu_budget():
    if env_j := os.environ.get('NDIV_JOBS'):
        return max(1, int(env_j))
    try:
        avail = len(os.sched_getaffinity(0))
    except AttributeError:
        avail = os.cpu_count() or 4
    try:
        cg = ''
        for line in open('/proc/self/cgroup'):
            if line.startswith('0::'):
                cg = line.strip().split(':', 2)[2].lstrip('/')
                break
        cur = os.path.join('/sys/fs/cgroup', cg)
        while True:
            p = os.path.join(cur, 'cpu.max')
            if os.path.exists(p):
                q, per = open(p).read().split()
                if q != 'max':
                    avail = min(avail, max(1, int(q) // int(per)))
            if cur == '/sys/fs/cgroup' or not cur.startswith('/sys/fs/cgroup/'):
                break
            cur = os.path.dirname(cur)
    except OSError:
        pass
    return max(1, avail)


BUDGET = _cpu_budget()
JOBS = min(8, BUDGET)
BLENDER_THREADS = max(1, min(4, BUDGET // 2 or 1))
BLENDER_DEPTH = max(1, min(4, BUDGET // BLENDER_THREADS))
HEAVY_DEPTH = max(1, min(3, BUDGET // 4 or 1))
WORKERS = max(1, min(4, BUDGET // HEAVY_DEPTH))

blender = lambda script, args: (
    f'nice blender -b --factory-startup -noaudio -t {BLENDER_THREADS} -P tools/{script}.py -- {args} > $out.log 2>&1 && ! grep -E "Error|Traceback" $out.log'
)
out.append(f'builddir = work\npool blender\n  depth = {BLENDER_DEPTH}\npool heavy\n  depth = {HEAVY_DEPTH}\n')
rule('mesh', blender('fbx2npz', '$in $out'), 'blender')
rule('clip', blender('mixamo2npz', '$in $out'), 'blender')
rule('body', blender('build_body', '$arg'), 'blender')
rule('unwrap_wig', blender('build_hair', '$arg'), 'blender')
rule('paint', 'nice ./py tools/paint.py $arg > $out.log', 'heavy')
rule('color', 'nice ./py -W ignore tools/color.py $arg', 'heavy')
rule('copy', 'cp $in $out')
rule('compose', 'nice ./py tools/hair_compose.py $arg > $out.log')
rule('wig', 'nice ./py tools/paint_hair.py $arg > $out.log', 'heavy')
rule('glb', 'nice ./py tools/export_glb.py $arg > $out.log')
rule('head', 'nice ./py tools/comms_face.py $arg > $out.log')
rule('under', 'nice ./py tools/under.py $arg > $out.log')
rule('surface', 'nice ./py -W ignore tools/redraw.py bake $arg > $out.log', 'heavy')
rule('jacket', 'nice ./py tools/jacket.py $arg > $out.log', 'heavy')
rule('trim', 'nice ./py -W ignore tools/trim.py $arg > $out.log')
rule('coat', 'nice ./py -W ignore tools/coat.py $arg > $out.log', 'heavy')
rule(
    'clips',
    'nice ./py tools/clip_fit.py work/clips > work/clips.log && ! grep -A9 FAILED work/clips.log && nice ./py tools/clip_library.py work/clips out',
    'heavy',
)
rule('fit', 'nice ./py tools/fit_data.py > $out.log')
rule('holds', 'nice ./py tools/holds.py > $out.log')
rule('pack', 'nice ./py tools/pack_mod.py $out $arg')
os.makedirs('out', exist_ok=True)
[os.makedirs(f'work/{d}', exist_ok=True) for d in ('mesh', 'body', 'look', 'hair', 'data', 'mixamo', 'trim', 'coat')]
RIG = T('rig', 'shoulder', 'armpit', 'iron', 'joints', 'round_off', 'gltfrig', 'grasp', 'raster') + ' config/body_defaults.json'
clips = json.load(open('config/clips.json'))
motions = sorted({c['mixamo'] for v in clips.values() for c in (v, v.get('right_arm', {})) if 'mixamo' in c})
libraries = ['out/UAL1_Standard.glb', 'out/UAL2.glb', 'out/UAL_Hand.glb', 'out/UAL_Smoke.glb', 'out/UAL_Drill.glb', 'out/run_m.glb'] + [
    f'out/{k}.json' for k in clips if k.startswith('dance/')
]
RELEASE = 'source/pilot_rework.zip'
missing = [n for n in motions if not os.path.exists(f'source/mixamo/{n}.fbx')]
if missing and not os.path.exists(RELEASE):
    sys.exit(
        f'No motion to build with. Either put {", ".join(missing)} (.fbx) into source/mixamo/, or download pilot_rework.zip from the releases page to {RELEASE}. See CONTRIBUTING.md.'
    )
for n in motions if not missing else []:
    edge('clip', f'work/mixamo/{n}.npz', f'source/mixamo/{n}.fbx', T('mixamo2npz'), name=n)
glbs = []
bodies = []
caps = []
for b in project.bodies():
    D = f'pilots/{b}/'
    for m in glob.glob(D + 'mesh/*.fbx'):
        n = os.path.basename(m)[:-4]
        edge('mesh', f'work/mesh/{b}_{n}.npz', m, T('fbx2npz'), name=f'{b}_{n}')
    worn = project.pilots(b)
    under = {
        f'{b}_{project.outfit_as_written(p)["like"]}' for p in worn if 'like' in project.outfit_as_written(p)
    }  # what a coat or a jacket covers
    for p in worn + sorted(under - set(worn)):
        o = project.outfit_as_written(p)
        mine = project.own_file(p)
        refs = ' '.join(project.ref(p, v) for v in ('front', 'back', 'left_side', 'right_side'))
        if project.trim(p) and p in worn:
            edge(
                'trim',
                f'work/trim/{p}.npz | work/look/trim_{p}.png work/look/trim_mr_{p}.png',
                f'work/body/{p}.npz {D}body.json {mine}',
                T('trim', 'export_glb', 'hair_shape', 'raster'),
                p,
            )
        if 'coat' in project.own(p) and p in worn:
            edge(
                'coat',
                f'work/coat/{p}.npz | work/look/coat_{p}.png work/look/coat_mr_{p}.png work/trim/{p}_coat.npz work/look/trim_{p}_coat.png work/look/trim_mr_{p}_coat.png',
                f'work/body/{p}.npz {mine} ' + ' '.join(sorted(glob.glob(f'{D}refs/{project.split(p)[1]}_coat/*.png'))),
                T('coat', 'trim', 'jacket', 'jacket_drawing', 'export_glb') + ' ' + RIG + f' {D}body.json',
                p,
            )
        o = project.outfit(p)
        if 'like' in project.outfit_as_written(p):
            o = {**o, 'like': project.outfit_as_written(p)['like']}
            like, slim = f'{b}_{o["like"]}', f'{b}_{o["under_jacket"]["slim"]}'
            cloth = f'{b}_{o["under_jacket"]["cloth"]["from"]}' if 'cloth' in o['under_jacket'] else ''
            edge(
                'under',
                f'work/body/{p}.npz | work/body/{p}_texels.npz work/look/atlas_{p}.png work/look/mr_{p}.png work/look/iris_{p}.png',
                f'work/body/{like}.npz work/body/{slim}.npz work/look/atlas_{like}.png'
                + (f' work/body/{cloth}.npz work/look/atlas_{cloth}.png' if cloth else ''),
                T('under', 'raster') + f' {D}body.json {mine}',
                p,
            )
            bodies += [f'work/look/atlas_{p}.png']
            continue
        edge(
            'body',
            f'work/body/{p}.npz',
            f'work/mesh/{b}_{o["mesh"]}.npz work/mesh/{b}_{project.body(b)["head_from"]}.npz',
            T('build_body', 'round_off', 'tailor') + f' {D}body.json {mine}',
            p,
        )
        edge(
            'paint',
            f'work/body/{p}_texels.npz',
            f'work/body/{p}.npz {refs}',
            T('paint', 'viewmap', 'overlay', 'raster') + f' {D}paint.json {mine}',
            p,
        )
        edge(
            'color',
            f'work/look/atlas_{p}.png | work/look/mr_{p}.png work/look/iris_{p}.png',
            f'work/body/{p}_texels.npz ' + ' '.join(again := sorted(glob.glob(f'{D}drawn/{project.split(p)[1]}/*.jpg'))),
            T(*['color', 'marks', 'face', 'viewmap'] + ['redraw', 'rig', 'shoulder', 'armpit', 'iron'] * bool(again))
            + f' {D}paint.json {D}face.json {D}body.json {mine}',
            p,
        )
        bodies += [f'work/look/atlas_{p}.png']
    for w in project.wigs(b):
        h = project.hair(w)
        wj = f'{D}{project.split(w)[1]}.json' + ' '.join(f' {D}hair_{k}.json' for k in project.origins(w))
        base = f'work/body/{b}_casual.npz'
        drawn = (h.get('drawing') or {}).get('of', w)
        drawn = ' '.join(sorted(glob.glob(f'pilots/{b}/refs/{project.split(drawn)[1]}/*.png')))
        if 'parts' in h:
            edge(
                'compose',
                f'work/mesh/{w}.npz',
                f'{wj} {base} '
                + ' '.join(sorted({f'work/mesh/{q.get("body", b)}_hair_{q["from"]}.npz' for q in h['parts'] if 'from' in q})),
                T('hair_compose', 'hair_shape', 'raster'),
                w,
            )
        elif 'of' in h:
            edge('copy', f'work/mesh/{w}.npz', f'work/mesh/{b}_hair_{h["of"]}.npz', name=w)
        edge('unwrap_wig', f'work/body/{w}.npz', f'work/mesh/{w}.npz', f'{T("build_hair", "soft", "project")} {wj}', w)
        edge(
            'wig',
            f'work/hair/{w}.npz | work/look/{w}.png',
            f'work/body/{w}.npz work/mesh/{w}.npz {base} {drawn}',
            T(
                'paint_hair',
                'hair_flows',
                'hair_drawing',
                'hair_ink',
                'hair_shape',
                'hair_compose',
                'overlay',
                'viewmap',
                'raster',
                'soft',
                'tailor',
            )
            + f' {wj} {D}body.json'
            + (f' tools/hair_back.py {D}back.json' if 'drape' in project.hair(w) else ''),
            w,
        )
        caps.append(f'work/hair/{w}.npz')


films = project.films()
for p in films:
    b = project.split(p)[0]
    edge(
        'head',
        f'work/body/{p}_head.npz | work/look/head_{p}.png work/look/iris_head_{p}.png',
        f'work/body/{p}.npz work/look/atlas_{p}.png pilots/{b}/refs/comms/cels.png pilots/comms/seat.png',
        T('comms_face', 'raster'),
        p,
    )


def glb(f, p, w, more=''):
    b = project.split(p)[0]
    edge(
        'glb',
        f,
        f'work/look/atlas_{p}.png'
        + (f' work/hair/{w}.npz work/look/{w}.png' if w else '')
        + (f' work/body/{p}_head.npz work/look/head_{p}.png' if p in films and w and more != 'fit' else '')
        + (f' work/trim/{p}.npz' if project.trim(p) else '')
        + (f' work/coat/{p}.npz' if 'coat' in project.own(p) else ''),
        T('export_glb', 'trim', 'coat', 'tuck', 'hair_shape', 'bow') + ' ' + RIG + f' pilots/{b}/body.json',
        f'{p} {f} {w or ""} {more}',
    )


models = [e[1:] for e in project.exports()] + [(p, w, False) for _, _, p, w in project.switched()]
for f, (p, w, cap) in sorted({project.glb(*e): e for e in models}.items()):
    glb('out/' + f, p, w, 'cap' if cap else '')
    glbs.append('out/' + f)
cuts = []
surfaces = {}
for j, p, _ in project.jackets():
    b = project.split(p)[0]
    drawn = sorted(glob.glob(f'pilots/{b}/drawn/jacket_{j}/*.jpg'))
    refs = ' '.join(sorted(glob.glob(f'pilots/{b}/refs/jacket_{j}/*.png')) + [f'pilots/{b}/refs/casual/front.png'])
    how = T('jacket', 'jacket_drawing', 'export_glb') + ' jackets/bomber.json ' + RIG + f' pilots/{b}/body.json'
    if drawn and (b, j) not in surfaces:
        surfaces[b, j] = f'work/look/jacket_{b}_{j}.png'
        edge(
            'surface',
            surfaces[b, j],
            f'work/body/{b}_casual.npz jackets/{j}.json work/look/atlas_{b}_casual.png {refs} ' + ' '.join(drawn),
            T('redraw') + ' ' + how,
            f'{b} {j}',
        )
    edge(
        'jacket',
        f'out/{p}_jacket_{j}.glb',
        f'work/body/{p}.npz jackets/{j}.json {refs} {surfaces.get((b, j), "")}',
        how,
        f'{p} {j} out/{p}_jacket_{j}.glb',
    )
    cuts.append(f'out/{p}_jacket_{j}.glb')
B = ' '.join(f'pilots/{b}/body.json' for b in project.bodies())
six = [
    (f'{b}_{o}', w) for b, w in (('female', 'bob'), ('male', 'crewcut')) for o in ('casual', 'hardsuit', 'uniform')
]  # the clips are fitted to these; another hairstyle does not ask for a new fit
for p, w in six:
    glb(f'work/fit/{p}_{w}.glb', p, f'{project.split(p)[0]}_hair_{w}', 'fit')
if not missing:
    edge(
        'clips',
        libraries[0] + ' | ' + ' '.join(libraries[1:]),
        'config/clips.json config/clip_cases.json '
        + ' '.join([f'work/mixamo/{n}.npz' for n in motions] + [f'work/body/{p}.npz' for p, _ in six]),
        T('clip_fit', 'arm_keys', 'holds', 'grasp', 'clip_pose', 'clip_body', 'clip_library', 'gltfrig')
        + ' '
        + RIG
        + ' '
        + B
        + ' || '
        + ' '.join(f'work/fit/{p}_{w}.glb' for p, w in six),
        name='every clip',
    )
edge(
    'fit',
    'work/data/assets/wardrobe/eyes/face_points.json | work/data/assets/wardrobe/hats/base/hat_bases.json',
    ' '.join(bodies + caps),
    T('fit_data', 'export_glb') + ' ' + RIG + ' ' + B,
    name='glasses and hats',
)
edge('holds', 'work/data/holds.done', ' '.join(bodies), T('holds') + ' ' + RIG + ' ' + B, name='props')
edge(
    'pack',
    f'out/{project.mod()["id"]}.zip',
    ' '.join(glbs + cuts)
    + ' '
    + (RELEASE if missing else ' '.join(libraries))
    + ' work/data/holds.done work/data/assets/wardrobe/eyes/face_points.json '
    + ' '.join(f'work/look/iris_head_{p}.png' for p in films),
    T('pack_mod', 'comms_face')
    + ' pilots/female/comms.json pilots/male/comms.json mod/mod.json config/switches.json mod/README.txt LICENSE-CODE-GPL-3.0.txt '
    + ' '.join(sorted(glob.glob('shaders/*'))),
    RELEASE if missing else '',
    name='mod',
)
open('work/build.ninja', 'w').write('\n'.join(out))
if __name__ == '__main__':
    lock = open('work/build.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)  # several agents may work here: one build at a time
    env = {
        **os.environ,
        'OPENBLAS_NUM_THREADS': '1',
        'OMP_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1',
        'NDIV_WORKERS': os.environ.get('NDIV_WORKERS', str(WORKERS)),
    }
    args = sys.argv[1:]
    j_args = [] if any(a == '-j' or a.startswith('-j') for a in args) else ['-j', str(JOBS)]
    sys.exit(subprocess.call(['ninja', '-f', 'work/build.ninja', *j_args, *args], env=env))
