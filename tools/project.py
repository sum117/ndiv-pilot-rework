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
    """b on top of a. null takes a key away."""
    c = {**a, **{k: merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}
    return {k: v for k, v in c.items() if v is not None}


def body(id):
    b = split(id)[0]
    c = merge(json.load(open(f'{ROOT}/config/body_defaults.json')), json.load(open(f'{ROOT}/pilots/{b}/body.json')))
    for n in c.get('files', []):  # (characters with a name, and outfits with a file of their own)
        q = json.load(open(f'{ROOT}/pilots/{b}/{n}.json'))
        c['outfits'][n] = q['outfit']
        if 'suit' in q:  # (what is worn under the coat, as it is before the coat presses it flat)
            c['outfits'][n + '_suit'] = q['suit']
        if 'under' in q:  # (the same suit without what does not fit in a jacket)
            c['outfits'][n + '_under'] = q['under']
    return c


def outfit(id):
    O = body(id)['outfits']
    o = O[split(id)[1]]
    k = o.get('like', o.get('of'))  # (like: the same suit drawn in under a jacket, of: another outfit cut from this one)
    return merge({a: v for a, v in outfit(split(id)[0] + '_' + k).items() if a not in ('game', 'of', 'like')}, o) if k else o


def outfit_as_written(id):
    """The same without what it takes from another outfit."""
    return body(id)['outfits'][split(id)[1]]


def own_file(id):
    """The path of an outfit's own file, empty for one that is written down in body.json and paint.json."""
    b, o = split(id)
    f = f'pilots/{b}/{o.removesuffix("_suit").removesuffix("_under")}.json'
    return f if os.path.exists(f'{ROOT}/{f}') else ''


def own(id):
    """One file for all that belongs to a character with a name or to an outfit listed in "files" of body.json: pilots/<body>/<outfit>.json with "outfit", "paint", "face" and "trim", and "suit" and "coat" for one in a coat."""
    f = own_file(id)
    return json.load(open(f'{ROOT}/{f}')) if f else {}


def named(id):
    """Is this a character of the story? The game shows each of them as one file, with one wig."""
    return 'file' in outfit(id).get('game', {})


def trim(id):
    """The loose parts of an outfit: those in its own file, or those it lists in body.json. "of" takes the parts of another outfit, for example in other colours."""
    t = own(id).get('trim') or outfit(id).get('trim')
    return {k: v for k, v in merge(trim(f'{split(id)[0]}_{t["of"]}'), t).items() if k != 'of'} if t and 'of' in t else t


def paint(id):
    b, o = split(id)
    P = json.load(open(f'{ROOT}/pilots/{b}/paint.json'))
    q = own(id).get('paint', {})
    return P[o] if o in P else merge(P[q['of']], q) if 'of' in q else q


def face(id):
    return merge(json.load(open(f'{ROOT}/pilots/{split(id)[0]}/face.json')), own(id).get('face', {}))


def hair(id):
    """A wig's file. "of" takes another wig of that body, and the file names only what differs."""
    b, h = split(id)
    c = json.load(open(f'{ROOT}/pilots/{b}/{h}.json'))
    if 'of' not in c:
        return c
    src = f'{b}_hair_{c["of"]}'
    h = hair(src)
    return {**{k: v for k, v in h.items() if k != 'shades'}, **c, 'drawing': {'of': src, **h.get('drawing', {}), **c.get('drawing', {})}}


def origins(id):
    """The styles a wig comes from by "of", the nearest first."""
    b, h = split(id)
    o = json.load(open(f'{ROOT}/pilots/{b}/{h}.json')).get('of')
    return [o, *origins(f'{b}_hair_{o}')] if o else []


def switches():
    """What the switches in mod.json's "settings" put in: {id: {"hair": {body: {style: wig}}, "outfit": {body: {prefix: outfit}}, "eyes": {pilot id: {tone: colour}}}}."""
    return json.load(open(f'{ROOT}/config/switches.json'))


def ref(id, view):
    b, o = split(id)
    return f'{ROOT}/pilots/{b}/refs/{o}/{view}.png'


def bodies():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{ROOT}/pilots/*/body.json'))


def pilots(b):
    return [f'{b}_{o}' for o, c in body(b)['outfits'].items() if c.get('game')]


def wigs(b):
    own = [outfit(p)['game']['wears'] for p in pilots(b) if 'wears' in outfit(p)['game']]
    switched = [w for s in switches().values() for w in s.get('hair', {}).get(b, {}).values()]
    return [f'{b}_hair_{h}' for h in body(b)['hair']['styles'] + own + switched]


def prefixes(p):
    """What the file names of an outfit's models begin with. An outfit that only a switch puts on ("game": {"switched": true}) has files of its own beside the textures, for the switch to point at."""
    g = outfit(p)['game']
    return g.get('prefixes', []) + ([f'pilot_rework/{p}_'] if g.get('switched') else [])


def films():
    """The pilots that the game's comms camera can film: it takes the models named hsd_ and mhs_, also those a switch puts there. Their head is a mesh of its own (tools/comms_face.py)."""
    pre = {'hsd_', 'mhs_'}
    put = {f'{b}_{o}' for s in switches().values() for b, O in s.get('outfit', {}).items() for k, o in O.items() if k in pre}
    return [p for b in bodies() for p in pilots(b) if p in put or pre & set(prefixes(p))]


def exports():
    """Every file the mod ships: (name in the game, pilot id, wig id or None, cap?). The cap is the wig without its loose parts, for under a hat."""
    out = []
    for b in bodies():
        h = body(b)['hair']
        for p in pilots(b):
            g = outfit(p)['game']
            out += [(g['bald'], p, None, False)] if g.get('bald') else []
            out += [(g['file'], p, f'{b}_hair_{g["wears"]}', False)] if 'file' in g else []
            for pre in prefixes(p):
                out += [(pre + s, p, f'{b}_hair_{s}', False) for s in h['styles'] if s != 'cap' or not h.get('cap')] + (
                    [(pre + 'cap', p, f'{b}_hair_{h["cap"]}', True)] if h.get('cap') else []
                )
    return out


def switched():
    """The models that a switch gives another wig: (switch, name in the game, pilot id, wig id)."""
    return [
        (i, pre + style, p, f'{b}_hair_{w}')
        for i, s in switches().items()
        for b, styles in s.get('hair', {}).items()
        for style, w in styles.items()
        for p in pilots(b)
        for pre in prefixes(p)
    ]


def redressed():
    """The models that a switch puts into another outfit: (switch, name in the game, name of the model it shows from then on, pilot id)."""
    own = {(p, w, cap): n for n, p, w, cap in exports() if n.startswith('pilot_rework/')}
    return [
        (i, n, own[p, w, cap], p)
        for i, s in switches().items()
        for b, outfits in s.get('outfit', {}).items()
        for pre, o in outfits.items()
        for p in [f'{b}_{o}']
        for n, q, w, cap in exports()
        if n.startswith(pre) and w
    ]


def jackets():
    """(style, pilot id, prefix of the game's files): each jacket is cut on each outfit the game puts it on."""
    return [
        (j, p, pre) for b in bodies() for p in pilots(b) for pre in outfit(p)['game'].get('jackets', []) for j in body(b).get('jackets', [])
    ]


def glb(p, w, cap):
    return p + (f'_{split(w)[1][5:]}' if w else '') + ('_cap' if cap else '') + '.glb'


def mod():
    return json.load(open(f'{ROOT}/mod/mod.json'))
