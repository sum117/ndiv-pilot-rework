"""Where things are. A pilot id is <body>_<outfit>, such as female_casual. A wig id is <body>_hair_<style>, such as female_hair_ponytail.
Everything that belongs to one body is in pilots/<body>/. config/body_defaults.json holds what bodies share; a body file overrides it."""

import json, os, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAME = os.path.expanduser(os.environ.get('NDIV_GAME', '~/NeverDieInVain'))  # the folder with NDIV.exe in it
KIT = GAME + '/mods/MODDING_KIT/game_files/'
STAGE = os.path.expanduser(
    os.environ.get('NDIV_STAGE', ROOT + '/work/stage')
)  # a copy of the game's public source, only for tools/clip_run.py
SCREEN = os.environ.get('NDIV_SCREEN', '').split()  # a command that gives a program a screen of its own, such as xvfb-run
DRAW = os.environ.get('NDIV_DRAW', '').split()  # your image model, only for tools/redraw.py (docs/redrawing-clothes.md)


def split(id):
    b, _, rest = id.partition('_')
    return b, rest


def merge(a, b):
    return {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}


def body(id):
    b = split(id)[0]
    return merge(json.load(open(f'{ROOT}/config/body_defaults.json')), json.load(open(f'{ROOT}/pilots/{b}/body.json')))


def outfit(id):
    O = body(id)['outfits']
    o = O[split(id)[1]]
    return merge({k: v for k, v in O[o['like']].items() if k != 'game'}, o) if 'like' in o else o


def paint(id):
    b, o = split(id)
    return json.load(open(f'{ROOT}/pilots/{b}/paint.json'))[o]


def face(id):
    return json.load(open(f'{ROOT}/pilots/{split(id)[0]}/face.json'))


def hair(id):
    b, h = split(id)
    return json.load(open(f'{ROOT}/pilots/{b}/{h}.json'))


def ref(id, view):
    b, o = split(id)
    return f'{ROOT}/pilots/{b}/refs/{o}/{view}.png'


def bodies():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{ROOT}/pilots/*/body.json'))


def pilots(b):
    return [f'{b}_{o}' for o, c in body(b)['outfits'].items() if c.get('game')]


def wigs(b):
    return [f'{b}_hair_{h}' for h in body(b)['hair']['styles']]


def exports():
    """Every file the mod ships: (name in the game, pilot id, wig id or None, cap?). The cap is the wig without its loose parts, for under a hat."""
    out = []
    for b in bodies():
        h = body(b)['hair']
        for p in pilots(b):
            g = outfit(p)['game']
            out += [(g['bald'], p, None, False)] if g.get('bald') else []
            for pre in g['prefixes']:
                out += [(pre + s, p, f'{b}_hair_{s}', False) for s in h['styles'] if s != 'cap' or not h.get('cap')] + (
                    [(pre + 'cap', p, f'{b}_hair_{h["cap"]}', True)] if h.get('cap') else []
                )
    return out


def jackets():
    """(style, pilot id, prefix of the game's files): each jacket is cut on each outfit the game puts it on."""
    return [
        (j, p, pre) for b in bodies() for p in pilots(b) for pre in outfit(p)['game'].get('jackets', []) for j in body(b).get('jackets', [])
    ]


def glb(p, w, cap):
    return p + (f'_{split(w)[1][5:]}' if w else '') + ('_cap' if cap else '') + '.glb'


def mod():
    return json.load(open(f'{ROOT}/mod/mod.json'))
