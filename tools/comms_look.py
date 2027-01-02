"""Shows pilots of the finished mod on the game's own comms camera (scripts/pilot_comms of the game's source in NDIV_STAGE), with the shaders of this folder, in a minute and without the game.
comms_look.py OUT.png 'hsd_bob;mood=1;at=0.5,1.2' 'pilot_rework/male_type77_messy;skin=3;eyes=#48c2bd;hair=#c89a5a' ...      one row per pilot
comms_look.py OUT.mp4 'hsd_bob;line=VOICE.wav' 'mhs_messy;line=VOICE.wav'      side by side, with the voice of the first
MOD=out/pilot_rework.zip    the zip to show.  SCALE=2    twice the size of the game's window.  mood: 0 neutral, 1 smile, 2 focused, 3 worried, 4 alarmed, 5 relieved. Without a line the mouth moves as in the game with a muted voice."""

import sys, os, json, re, shutil, subprocess

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools.pack_mod import shader, SHADERS
from tools.project import ROOT, STAGE, SCREEN

PRJ = ROOT + '/work/godot/comms_look'
FPS = 30


def main(out, shots):
    shutil.rmtree(PRJ, ignore_errors=True)
    os.makedirs(PRJ + '/scripts/pilot_comms')
    os.makedirs(PRJ + '/shaders')
    os.makedirs(PRJ + '/frames')
    for f in ('atlas', 'face', 'feed', 'speech'):
        shutil.copy(f'{STAGE}/scripts/pilot_comms/{f}.gd', PRJ + '/scripts/pilot_comms/')
    for f in ('pilot_comms_face', 'set4_hair_tint'):
        shutil.copy(f'{STAGE}/shaders/{f}.gdshader', PRJ + '/shaders/')
    open(PRJ + '/project.godot', 'w').write(
        'config_version=5\n[application]\nconfig/name="comms_look"\nconfig/features=PackedStringArray("4.7", "Forward Plus")\n[display]\nwindow/size/viewport_width=64\nwindow/size/viewport_height=64\n'
    )
    t = open(ROOT + '/tools/comms_look.gd').read()
    for n in re.findall(r'#--- (\w+\.gd)\n', t):  # (the two classes of the game that face.gd asks for its colours)
        open(f'{PRJ}/{n}', 'w').write(re.search(rf'#--- {n}\n(.*?)(?=#--- |\Z)', t, re.S)[1])
    jobs = []
    for k, s in enumerate(shots):
        model, *more = s.split(';')
        j = {'model': model, 'mood': 0, 'line': '', 'at': '', **dict(m.split('=', 1) for m in more)}
        j['line'] = os.path.abspath(j['line']) if j['line'] else ''
        j['film'] = out.endswith('.mp4')
        j['at'] = [float(x) for x in j['at'].split(',')] if j['at'] else [0.1, 0.5, 0.8, 1.1, 1.4]
        j['out'] = f'{PRJ}/frames/{k:02d}'
        jobs.append(j)
    json.dump(
        {
            'mod': os.path.abspath(os.environ.get('MOD', ROOT + '/out/pilot_rework.zip')),
            'scale': float(os.environ.get('SCALE', 1)),
            'fps': FPS,
            'shaders': {n: shader(n) for n in SHADERS} if 'PLAIN' not in os.environ else {},
            'jobs': jobs,
        },
        open(PRJ + '/jobs.json', 'w'),
    )
    run = lambda *a, screen=(): subprocess.run(
        [*screen, 'nice', 'godot', '--path', PRJ, '--audio-driver', 'Dummy', *a], capture_output=True, text=True, timeout=900
    )
    run('--headless', '--import')
    r = run('--fixed-fps', str(FPS), '--script', 'res://look.gd', screen=SCREEN)
    print(*[l for l in (r.stdout + r.stderr).splitlines() if re.search('ERROR|rror:|FACE|at:', l)][:20], sep='\n')
    from glob import glob

    if out.endswith('.mp4'):
        n = len(jobs)
        ins = [x for j in jobs for x in ('-framerate', str(FPS), '-i', j['out'] + '_%04d.png')]
        voice = ['-i', jobs[0]['line']] if jobs[0]['line'] else ['-f', 'lavfi', '-i', 'anullsrc', '-shortest']
        mix = ''.join(f'[{i}:v]' for i in range(n)) + (f'hstack={n}[v]' if n > 1 else 'null[v]')
        subprocess.run(
            ['ffmpeg', '-y', '-loglevel', 'error', *ins, *voice, '-filter_complex', mix, '-map', '[v]', '-map', f'{n}:a']
            + ['-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-movflags', '+faststart', out],
            check=True,
        )
    else:
        f = sorted(glob(PRJ + '/frames/*.png'))
        subprocess.run(['magick', 'montage', *f, '-tile', f'{len(f) // len(jobs)}x', '-geometry', '+2+2', out], check=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
