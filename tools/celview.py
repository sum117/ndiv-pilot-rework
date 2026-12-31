"""Draws finished GLBs with the mod's own shaders under the game's lights, without the game.
celview.py OUT.png 'LIGHT;a.glb+b.glb;yaw,pitch;x,y,z,span[;clip@seconds][;tint=#hex][;skin=#hex][;plain]' ...    LIGHT is room, studio or wardrobe, plain is the game's look before the cel shader. TILE=3 W=700 H=900"""

import sys, os, json, re, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRJ = ROOT + '/work/godot/celview'
sys.path.insert(0, ROOT)
from tools.pack_mod import shader
from tools.project import SCREEN


def main(out, shots):
    W, H, tile = (int(os.environ.get(k, v)) for k, v in (('W', 700), ('H', 900), ('TILE', 3)))
    os.makedirs(PRJ + '/shaders', exist_ok=True)
    jobs = []
    open(PRJ + '/project.godot', 'w').write(
        'config_version=5\n[application]\nconfig/name="celview"\nconfig/features=PackedStringArray("4.7", "Forward Plus")\n[display]\nwindow/size/viewport_width=64\nwindow/size/viewport_height=64\n'
    )
    for n in ('set4_skin', 'set4_hair_tint'):
        open(f'{PRJ}/shaders/{n}.gdshader', 'w').write(shader(n))
    open(PRJ + '/view.gd', 'w').write(open(ROOT + '/tools/celview.gd').read())
    for k, s in enumerate(shots):
        l, parts, eye, look, *more = s.split(';')
        x, y, z, span = map(float, look.split(','))
        j = dict(
            out=f'{PRJ}/{k:02d}.png',
            size=[W, H],
            light=l,
            cel='plain' not in more,
            parts=[os.path.abspath(p) for p in parts.split('+')],
            eye=[float(a) for a in eye.split(',')],
            look=[x, y, z],
            span=span,
        )
        for m in more:
            if '@' in m:
                j['clip'], a = m.split('@')
                j['at'] = float(a)
            elif m[:5] in ('tint=', 'skin='):
                j[m[:4]] = m[5:]
        jobs.append(j)
    json.dump(jobs, open(PRJ + '/jobs.json', 'w'))
    [os.remove(j['out']) for j in jobs if os.path.exists(j['out'])]
    r = subprocess.run([*SCREEN, 'nice', 'godot', '--path', PRJ, '--script', 'res://view.gd'], capture_output=True, text=True, timeout=1500)
    bad = [l for l in (r.stdout + r.stderr).splitlines() if re.search('ERROR|error', l)]
    print(*bad[:12], sep='\n')
    subprocess.run(['magick', 'montage', *[j['out'] for j in jobs], '-tile', f'{tile}x', '-geometry', '+2+2', out], check=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
