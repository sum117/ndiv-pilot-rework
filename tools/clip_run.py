"""Plays the clips in a private copy of the game's public source, with the game's own code. NDIV_STAGE names the copy. Its models have to be in it, imported once with Godot.
clip_run.py dump OUT [libs=DIR] [cases=a,b] [models=ours|game|all]     bone poses of every frame, OUT.bin and OUT.json
clip_run.py film DIR [libs=DIR] [groups=idle life,sitting] [cases=a,b] [fps=30]     one H.264 film per group, the game's own pilot beside ours
clip_run.py reel OUT.mp4 libs=DIR cases=sit:4,can_sip:3.2 [outfit=casual]     close up, hers before and after, his before and after, with the mod's own shaders; the number is the seconds. drill_salute:3@female_uniform+male_uniform shows those of ours, idle:4@kurenai_coat_rigged~+kurenai_coat_rigged a model of the game with its own clips (~) and with ours. A third part sets the view: walk:6@fu_braid~+female_uniform_braid@yaw=20/spin=-20/size=1.6/gap=0.9
libs=DIR holds UAL1_Standard.glb, UAL2.glb, UAL_Hand.glb, UAL_Smoke.glb, UAL_Drill.glb and dance/*.json. A file that is not there: the game's own."""

import sys, os, json, glob, shutil, subprocess, time, hashlib, tempfile

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.project import ROOT, STAGE, SCREEN

CAST = STAGE + '/assets/pilots/set4'
SET = 'assets/pilots/set4/'
FILES = {'ual': 'UAL1_Standard.glb', 'ual2': 'UAL2.glb', 'hand': 'UAL_Hand.glb', 'smoke': 'UAL_Smoke.glb', 'drill': 'UAL_Drill.glb'}
PLACE = {'ual': 'ual', 'ual2': 'ual2', 'hand': 'hand', 'smoke': 'hand', 'drill': 'hand'}
# outfit: (our file, the name the game knows it by, the game's own)
WHO = {
    'female_casual': ('female_casual_bob', 'master_bob', 'master_bob'),
    'female_hardsuit': ('female_hardsuit_bob', 'hsd_bob', 'hardsuit_hd_rigged'),
    'female_uniform': ('female_uniform_bob', 'fu_bob', 'female_uniform_rigged'),
    'male_casual': ('male_casual_crewcut', 'm_crewcut', 'm_crewcut'),
    'male_hardsuit': ('male_hardsuit_crewcut', 'mhs_crewcut', 'mhs_crewcut'),
    'male_uniform': ('male_uniform_crewcut', 'mu_crewcut', 'mu_crewcut'),
}


def cases(groups=None):
    d = json.load(open(ROOT + '/config/clip_cases.json'))
    return {g: c for g, c in d.items() if not groups or g in groups}


def put(files):
    """Imports GLBs (source, place in the stage, a file of the game whose settings count) in a small project of its own, because the stage takes minutes to scan."""
    h = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else ''
    scn = lambda r, d: f'{r}/.godot/imported/{os.path.basename(d)}-{hashlib.md5(("res://" + d).encode()).hexdigest()}.scn'
    new = [(s, d, l) for s, d, l in files if h(f'{STAGE}/{d}') != h(s) or not os.path.exists(scn(STAGE, d))]
    if not new:
        return
    m = tempfile.mkdtemp(dir=os.path.dirname(STAGE))
    open(m + '/project.godot', 'w').write(
        'config_version=5\n[application]\nconfig/name="clips"\nconfig/features=PackedStringArray("4.7", "Forward Plus")\n'
    )
    for s, d, l in new:
        os.makedirs(os.path.dirname(f'{m}/{d}'), exist_ok=True)
        shutil.copy(s, f'{m}/{d}')
        t = open(f'{STAGE}/{l}.import').read()
        open(f'{m}/{d}.import', 'w').write(
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{d}"\n\n'
            + t[t.index('[params]') :]
        )
    r = subprocess.run(['nice', '-n', '10', 'godot', '--headless', '--path', m, '--import'], capture_output=True, text=True, timeout=280)
    for s, d, l in new:
        if not os.path.exists(scn(m, d)):
            sys.exit('import failed: ' + d + '\n' + r.stderr[-800:])
    for q in glob.glob(m + '/.godot/imported/*'):
        shutil.copy(q, STAGE + '/.godot/imported/')
    shutil.copytree(m, STAGE, dirs_exist_ok=True, ignore=lambda d, n: [x for x in n if x in ('.godot', 'project.godot')])
    shutil.rmtree(m)
    print('imported', len(new), 'files')


def godot(*a, film=False, t=3000):
    env = {**os.environ, 'XDG_DATA_HOME': STAGE + '-data'}
    cmd = ['nice', '-n', '10', 'godot', '--path', STAGE, '--audio-driver', 'Dummy', *a]
    cmd = [*SCREEN, *cmd] if film else cmd
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=t)
    e = [l for l in (r.stdout + r.stderr).splitlines() if 'SCRIPT ERROR' in l or 'Parse Error' in l or 'at: ' in l and 'clip_stage' in l]
    print(*sorted(set(e))[:12], sep='\n') if e else None
    return r


def prepare(libs):
    for f in ('clip_stage.gd',):
        shutil.copy(f'{ROOT}/tools/{f}', f'{STAGE}/{f}')
    open(STAGE + '/clip_stage.tscn', 'w').write(
        '[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://clip_stage.gd" id="1"]\n[node name="ClipStage" type="Node3D"]\nscript = ExtResource("1")\n'
    )
    new = [(f'{ROOT}/out/{o}.glb', f'{SET}ours/{g}.glb', SET + 'master_bob.glb') for o, g, _ in WHO.values()]
    tag = os.path.basename(os.path.normpath(libs)) if libs else ''
    L = {}
    D = {}
    if libs:
        for k, f in FILES.items():
            if os.path.exists(f'{libs}/{f}'):
                dst = f'clips_{tag}/{f}'
                new.append((f'{libs}/{f}', dst, f'assets/quaternius/{PLACE[k]}/{f}'))
                L[k] = 'res://' + dst
        D = {os.path.basename(p)[:-5]: os.path.abspath(p) for p in glob.glob(libs + '/dance/*.json')}
    put(new)
    holds = f'{STAGE}/ours_holds.json'
    h = json.load(open(STAGE + '/data/prop_holds.json'))
    [h.update(json.load(open(p))) for p in glob.glob(ROOT + '/work/data/patches/*/data/prop_holds.json')]
    json.dump(h, open(holds, 'w'))
    mine = lambda w: {'name': w, 'body': w.split('_')[0], 'path': f'res://{SET}ours/{WHO[w][1]}.glb', 'holds': holds}
    its = lambda w: {
        'name': w + '_game',
        'body': w.split('_')[0],
        'path': f'res://{SET}{WHO[w][2]}.glb',
        'holds': STAGE + '/data/prop_holds.json',
        'old': True,
    }
    return L, D, mine, its


def dump(out, libs=None, only=None, models='ours', frames=60):
    L, D, mine, its = prepare(libs)
    C = [c for g in cases().values() for c in g if (not only or c['id'] in only) and (c['kind'] != 'dance' or c['clip'] in D)]
    M = []
    for w in WHO:
        M += [mine(w)] if models != 'game' else []
        M += [its(w)] if models != 'ours' else []
    if models == 'cast':
        M = [{**its(w), 'old': False} for w in WHO]
    jobs = []
    for k, (cs, ms) in enumerate(
        ((lambda c: c['kind'] != 'drill', False), (lambda c: c['kind'] == 'drill' or c['kind'] != 'hold' and c.get('sit'), True))
    ):  # uniforms: the drill, and chairs, where the skirt is in the way
        cs = [c for c in C if cs(c)]
        ms = [m for m in M if ('uniform' in m['name']) == ms]
        if cs:
            jobs.append({'cases': cs, 'models': ms, 'libs': L, 'dances': D, 'out': os.path.abspath(f'{out}_{k}'), 'frames': frames})
    j = os.path.abspath(out) + '_job.json'
    json.dump({'mode': 'dump', 'jobs': jobs}, open(j, 'w'))
    godot('--headless', '--fixed-fps', '30', 'res://clip_stage.tscn', '--', '--job=' + j, t=3000)
    os.remove(j)
    jobs = [x['out'] for x in jobs]
    idx = []
    at = 0
    with open(out + '.bin', 'wb') as f:
        for j in jobs:
            for e in json.load(open(j + '.json')):
                idx.append({**e, 'start': e['start'] + at})
            b = open(j + '.bin', 'rb').read()
            f.write(b)
            at += len(b) // 48
            for x in ('.json', '.bin'):
                os.remove(j + x)
    json.dump(idx, open(out + '.json', 'w'))
    print(len(idx), 'takes', sum(e['frames'] for e in idx), 'frames ->', out)


def film(folder, libs=None, groups=None, only=None, fps=30):
    L, D, mine, its = prepare(libs)
    os.makedirs(folder, exist_ok=True)
    cell = lambda w, v: {
        'name': w.replace('_', ' ') + ', ' + v,
        'old': its(w),
        'new': mine(w),
        'instead': {'drill': {'old': its(w.split('_')[0] + '_uniform'), 'new': mine(w.split('_')[0] + '_uniform')}},
    }
    rows = [[cell(f'{b}_{o}', v) for o in ('casual', 'hardsuit') for v in ('front', 'side')] for b in ('female', 'male')]
    M = [its(w) for w in WHO]
    for g, cs in cases(groups).items():
        cs = [c for c in cs if (c['kind'] != 'dance' or c['clip'] in D) and (not only or c['id'] in only)]
        if not cs:
            print(g, 'nothing to film')
            continue
        n = g.replace(' ', '_')
        j = f'{STAGE}/job_{n}.json'
        avi = f'{STAGE}-{n}.avi'
        json.dump({'mode': 'film', 'cases': cs, 'models': M, 'libs': L, 'dances': D, 'rows': rows, 'fps': fps}, open(j, 'w'))
        t = time.time()
        godot(
            '--write-movie',
            avi,
            '--fixed-fps',
            str(fps),
            '--resolution',
            '1920x1080',
            'res://clip_stage.tscn',
            '--',
            '--job=' + j,
            film=True,
        )
        o = f'{folder}/{n}.mp4'
        subprocess.run(
            [
                'nice',
                'ffmpeg',
                '-y',
                '-loglevel',
                'error',
                '-i',
                avi,
                '-an',
                '-vf',
                'scale=1920:1080:in_range=full:out_range=tv,format=yuv420p',
                '-r',
                str(fps),
                '-c:v',
                'libx264',
                '-crf',
                '19',
                '-preset',
                'fast',
                '-threads',
                '6',
                '-movflags',
                '+faststart',
                o,
            ]
        )
        os.remove(avi)
        print(o, os.path.getsize(o) // 1024, 'KB', round(time.time() - t), 's')


def reel(out, libs, only, outfit='casual', fps=30):
    from tools.pack_mod import shader

    L, D, mine, its = prepare(libs)
    every = {c['id']: c for g in cases().values() for c in g}
    C = []
    old = {n: open(f'{STAGE}/shaders/{n}.gdshader').read() for n in ('set4_skin', 'set4_hair_tint')}
    ours = lambda x: x.split('_')[0] in ('female', 'male') and os.path.exists(f'{ROOT}/out/{x}.glb')
    name = {
        'female_casual': 'master',
        'female_hardsuit': 'hsd',
        'female_uniform': 'fu',
        'male_casual': 'm',
        'male_hardsuit': 'mhs',
        'male_uniform': 'mu',
    }  # (the game reads the body from the file's name)

    def place(x):
        if not ours(x):
            return f'{SET}{x.replace("~", "_own")}.glb'
        p, style = x.rsplit('_', 1)
        # the outfits that share the hardsuit's names in the game each get a folder
        return f'{SET}ours/{name[p]}_{style}.glb' if p in name else f'{SET}ours/{p}/{"hsd" if p[0] == "f" else "mhs"}_{style}.glb'

    cast = lambda x: {
        **mine('female_casual' if x.startswith(('female', 'master', 'hsd', 'fu', 'kurenai', 'yashiro')) else 'male_casual'),
        'name': x,
        'path': 'res://' + place(x),
        'old': x[-1] == '~',
        **({} if ours(x) else {'holds': STAGE + '/data/prop_holds.json'}),
    }
    cell = lambda w, f: {'any': f(w), 'drill': f(w.split('_')[0] + '_uniform')}
    for o in only:
        o, w, v = (o.split('@') + ['', ''])[:3]
        i, _, h = o.partition(':')
        C.append(
            {
                **every[i],
                'hold': float(h or 4),
                **{a: float(b) for a, b in (t.split('=') for t in v.split('/') if t)},
                **({'cells': [(lambda m: {'any': m, 'drill': m})(mine(x) if x in WHO else cast(x)) for x in w.split('+')]} if w else {}),
            }
        )
    more = sorted({x for o in only if '@' in o for x in o.split('@')[1].split('+') if x not in WHO})
    put(
        [
            (f'{ROOT}/out/{x}.glb', place(x), SET + 'master_bob.glb')
            if ours(x)
            else (f'{CAST}/{x.rstrip("~")}.glb', place(x), SET + 'female_uniform_rigged.glb')
            for x in more
        ]
    )
    tag = os.path.basename(out).split('.')[0]
    j = f'{STAGE}/job_{tag}.json'
    avi = f'{STAGE}-{tag}.avi'
    json.dump(
        {
            'mode': 'reel',
            'cases': C,
            'models': [its(w) for w in WHO] + [cast(x) for x in more],
            'libs': L,
            'dances': D,
            'fps': fps,
            'cells': [cell(f'{b}_{outfit}', f) for b in ('female', 'male') for f in (its, mine)],
        },
        open(j, 'w'),
    )
    try:
        for n in old:
            open(f'{STAGE}/shaders/{n}.gdshader', 'w').write(shader(n))
        godot(
            '--write-movie',
            avi,
            '--fixed-fps',
            str(fps),
            '--resolution',
            '1920x1080',
            'res://clip_stage.tscn',
            '--',
            '--job=' + j,
            film=True,
        )
    finally:
        for n, t in old.items():
            open(f'{STAGE}/shaders/{n}.gdshader', 'w').write(t)
    subprocess.run(
        [
            'nice',
            'ffmpeg',
            '-y',
            '-loglevel',
            'error',
            '-i',
            avi,
            '-an',
            '-vf',
            'scale=1920:1080:in_range=full:out_range=tv,format=yuv420p',
            '-r',
            str(fps),
            '-c:v',
            'libx264',
            '-crf',
            '16',
            '-preset',
            'fast',
            '-threads',
            '6',
            '-movflags',
            '+faststart',
            out,
        ]
    )
    os.remove(avi)
    print(out, os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if '=' not in x]
    k = dict(x.split('=', 1) for x in sys.argv[1:] if '=' in x)
    if a[0] == 'dump':
        dump(a[1], k.get('libs'), k.get('cases') and k['cases'].split(','), k.get('models', 'ours'), int(k.get('frames', 60)))
    elif a[0] == 'reel':
        reel(a[1], k.get('libs'), k['cases'].split(','), k.get('outfit', 'casual'))
    else:
        film(
            a[1], k.get('libs'), k.get('groups') and k['groups'].split(','), k.get('cases') and k['cases'].split(','), int(k.get('fps', 30))
        )
