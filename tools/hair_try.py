"""Variants of a wig beside each other, with the mod's shader. hair_try.py OUT.png PILOT WIG NAME 'python that changes c' ...
c is the content of the wig's JSON file: now 'pass' calmer 'c["drawing"]["calm"] = .2'. No source and no built file is changed: models and textures go to work/try/<wig>/. EYES='40,0 0,0 90,0', LOOK_AT='0,1.64,0,.48'
CLAY=1 shows only the shape, without paint. It takes a few seconds: use it until the outline is right"""

import sys, os, json, subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tools import project


def step(tool, wig, d, *args):
    """Runs a build step in this process, with the variant in the place of the wig's file and its results."""
    import runpy, cv2, numpy as np

    had, load, read = project.hair, np.load, cv2.imread
    c = json.load(open(f'{d}/variant.json'))
    at = {f'work/hair/{wig}.npz': f'{d}/{wig}.npz', f'work/look/{wig}.png': f'{d}/{wig}.png'}
    project.hair = lambda i: c if i == wig else had(i)
    np.load = lambda f, *a, **k: load(at.get(f, f), *a, **k)
    cv2.imread = lambda f, *a: read(at.get(f, f), *a)
    sys.argv = [tool, *args]
    runpy.run_path(f'tools/{tool}.py', run_name='__main__')


def variant(pilot, wig, name, change):
    d = f'work/try/{wig}/{name}'
    os.makedirs(d, exist_ok=True)
    c = project.hair(wig)
    exec(change, {'c': c})
    json.dump(c, open(f'{d}/variant.json', 'w'), indent=1)
    clay = bool(os.environ.get('CLAY'))
    for args in [('paint_hair', wig, d, wig) + ('place',) * clay] + [('export_glb', wig, d, pilot, f'{d}.glb', wig)] * (not clay):
        r = subprocess.run(
            ['./py', 'tools/hair_try.py', 'step', *args], capture_output=True, text=True, env={**os.environ, 'LOOK': d, 'HAIR': d}
        )
        if r.returncode:
            sys.exit(f'{name}: {r.stderr[-1500:]}')
    return f'{d}.glb'


if __name__ == '__main__':
    if sys.argv[1] == 'step':
        step(*sys.argv[2:])
    else:
        from tools import celview

        out, pilot, wig, *rest = sys.argv[1:]
        with ThreadPoolExecutor(3) as ex:
            glbs = list(ex.map(lambda a: variant(pilot, wig, *a), zip(rest[::2], rest[1::2])))
        eyes = os.environ.get('EYES', '40,0 0,0 90,0').split()
        if os.environ.get('CLAY'):
            import cv2, numpy as np
            from tools import hair_clay

            for g in glbs:
                os.environ['HAIR'] = g[:-4]
                hair_clay.on(f'{g[:-4]}/clay.png', wig, *eyes)
            cv2.imwrite(out, np.vstack([cv2.imread(f'{g[:-4]}/clay.png') for g in glbs]))
            sys.exit()
        os.environ['TILE'] = str(len(glbs))
        at = os.environ.get('LOOK_AT', '0,1.64,0,.48')
        celview.main(out, [f'room;{g};{e};{at}' for e in eyes for g in glbs])
