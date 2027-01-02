"""Imports the finished pilots with Godot and packs an asset-only mod zip.
pack_mod.py out/mod.zip [RELEASE.zip]      with a release of this mod, its clips are used as they are (for a build without the Mixamo files)"""

import sys, os, re, json, fcntl, hashlib, shutil, subprocess, tempfile, zipfile, cv2, numpy as np

sys.path.insert(0, __file__.rsplit('/', 2)[0])
from tools import project
from tools.project import ROOT

TEX = 'pilot_rework'
PICTURES = {}
PICTURE = '[params]\n\ncompress/mode=0\ncompress/lossy_quality=0.7\nmipmaps/generate=true\nmipmaps/limit=-1\nroughness/mode=0\nprocess/fix_alpha_border=true\nprocess/size_limit=0\ndetect_3d/compress_to=1\n'
PRJ = ROOT + '/work/godot/mod'
SET = 'assets/pilots/set4'
GAME = project.KIT
KIT = GAME + SET
CLIPS = [
    'assets/quaternius/' + c
    for c in ('ual/UAL1_Standard.glb', 'ual2/UAL2.glb', 'hand/UAL_Hand.glb', 'hand/UAL_Smoke.glb', 'hand/UAL_Drill.glb')
]
RUN = 'assets/chibi_anim/run_m.glb'  # (the men's run of the game's old body, a skeleton without a mesh)
DANCE = 'assets/anim/dance'
BINDS = 'jacket_binds.gd'  # (the jackets' import script)
SHADERS = [
    'set4_skin',
    'set4_hair_tint',
    'pilot_comms_face',
]  # (the game's own, changed: the pilots' cel light, and their drawn face on the comms camera)
ON_COMMS = '_comms'
PASS = {
    'hair': 'set4_hair_tint' + ON_COMMS,
    'pilot_body': 'set4_skin' + ON_COMMS,
    'trim': 'set4_skin' + ON_COMMS,
}  # (a second pass over what keeps its plain material, drawn only on the comms camera)
SHADERS += sorted(set(PASS.values()))
LIKE = {'pilot_face': 'pilot_body'}  # (the head is a mesh of its own only for that camera)


def shader(name):
    t = open(f'{ROOT}/shaders/{name.removesuffix(ON_COMMS)}.gdshader').read()
    for k in ('toon', 'comms'):
        t = t.replace(f'//{{{k}}}\n', open(f'{ROOT}/shaders/{k}.gdshaderinc').read())
    if name.endswith(ON_COMMS):
        t = t.replace('shader_type spatial;\n', 'shader_type spatial;\nrender_mode cull_disabled;\n#define COMMS_PASS\n')
    return t.replace('//{faces}\n', faces())


def faces():
    """The numbers of pilots/<body>/comms.json for the shader of the drawn face: the woman's first, then the man's."""
    F = [json.load(open(f'{ROOT}/pilots/{b}/comms.json')) for b in ('female', 'male')]
    from tools.comms_face import CELS, SEAT

    v = lambda x: (
        f'vec{len(x)}({", ".join(f"{float(a):g}" + ("" if "." in f"{float(a):g}" else ".0") for a in x)})'
        if isinstance(x, (list, tuple))
        else f'{float(x)}'
    )
    one = lambda t, n, x: f'const {t} {n} = {v(x)};\n'
    two = lambda t, n, k: f'const {t} {n}[{sum(map(len, k))}] = {{ {", ".join(v(x) for q in k for x in q)} }};\n'
    lin = lambda c: [round(((x / 255 + 0.055) / 1.055) ** 2.4, 3) for x in c]
    return (
        one('vec4', 'CELS', CELS)
        + one('vec4', 'SEAT', SEAT)
        + ''.join(two('vec2', k.upper() + '_FROM', [[f['cells'][k]] for f in F]) for k in ('eye', 'brow', 'mouth'))
        + ''.join(two('vec2', k.upper(), [[f[k]] for f in F]) for k in ('iris_at', 'rim_y', 'jaw_y'))
        + ''.join(two('float', k.upper(), [[f[k]] for f in F]) for k in ('middle_x', 'cheeks_y'))
        + ''.join(two('float', k.upper(), [f[k] for f in F]) for k in ('iris_shift', 'iris_size'))
        + two('vec4', 'CLEAN', [f['clean'] for f in F])
        + two('vec3', 'SKIN', [[lin(f['skin'])] for f in F])
        + two('vec3', 'IRIS', [[f['iris']] for f in F])
    )


def params(path, drop=()):
    t = open(path).read()
    t = t[t.index('[params]') :]
    return re.sub(r'import_script/path=.*', 'import_script/path=""', t)


def material(kind, albedo, normal, orm, films=False):
    """The cel look as a material file. The game itself puts its skin and hair shaders on a pilot in the rooms, but only over a plain material, so bodies and hair get Godot's own toon light, for the screens that show them without those shaders. Nothing touches a jacket: it carries the shader itself."""
    f = [f'res://{SET}/{TEX}/{n}' for n in (albedo, normal, orm)]
    n = f'{TEX}/{os.path.splitext(albedo)[0]}_{hashlib.md5("".join(f).encode()).hexdigest()[:4]}{ON_COMMS if films else ""}.tres'
    r = [f'[ext_resource type="Texture2D" path="{p}" id="{k}"]' for k, p in enumerate(f)]
    e = lambda k: f'ExtResource("{k}")'
    if kind == 'jacket':
        head = 'ShaderMaterial'
        r += ['[ext_resource type="Shader" path="res://shaders/set4_skin.gdshader" id="3"]']
        v = {
            'shader': e(3),
            'shader_parameter/albedo_tex': e(0),
            'shader_parameter/normal_tex': e(1),
            'shader_parameter/orm_tex': e(2),
            'shader_parameter/has_normal': 'true',
            'shader_parameter/has_orm': 'true',
            'shader_parameter/roughness': '1.0',
            'shader_parameter/metallic': '1.0',
        }
    else:
        head = 'StandardMaterial3D'
        v = {
            'cull_mode': 2,
            'diffuse_mode': 3,
            'specular_mode': 2,
            'metallic_specular': '0.0',
            'albedo_texture': e(0),
            'metallic': '1.0',
            'metallic_texture': e(2),
            'metallic_texture_channel': 2,
            'roughness': '0.08',
            'roughness_texture': e(2),
            'roughness_texture_channel': 1,
            'normal_enabled': 'true',
            'normal_texture': e(1),
            'texture_repeat': 'false',
        }
    if kind == 'pilot_body':
        v.update(
            albedo_color='Color(0.55, 0.55, 0.55, 1)',
            emission_enabled='true',
            emission='Color(0, 0, 0, 1)',
            emission_energy_multiplier='0.4',
            emission_texture=e(0),
        )  # (the Clothing Studio adds up a sun, a second light and a strong ambient light: part of the light is fixed here, so that no patch burns out)
    if films and kind in PASS:  # (the pass has no size on any other camera)
        r += [f'[ext_resource type="Shader" path="res://shaders/{PASS[kind]}.gdshader" id="3"]']
        p = {
            'shader': e(3),
            'shader_parameter/albedo_tex': e(0),
            'shader_parameter/normal_tex': e(1),
            'shader_parameter/orm_tex': e(2),
            'shader_parameter/has_normal': 'true',
            'shader_parameter/has_orm': 'true',
        }
        r += ['\n[sub_resource type="ShaderMaterial" id="comms"]\n' + '\n'.join(f'{k} = {x}' for k, x in p.items())]
        v['next_pass'] = 'SubResource("comms")'
    open(f'{PRJ}/{SET}/{n}', 'w').write(
        f'[gd_resource type="{head}" format=3]\n\n' + '\n'.join(r) + '\n\n[resource]\n' + ''.join(f'{k} = {x}\n' for k, x in v.items())
    )
    return f'res://{SET}/{n}'


def picture(a, how=PICTURE):
    """The import settings of the picture at the path a of the pack."""
    open(f'{PRJ}/{a}.import', 'w').write(
        '[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n[deps]\n\n' + f'source_file="res://{a}"\n\n' + how
    )


def share(src, dst, label, up='', kind=None):
    """Copies a GLB and moves its pictures into files of their own. Equal pictures become one file: every hairstyle of a pilot uses the same body picture. "kind" gives all of its surfaces but the hair one look. Returns the import settings that give its surfaces the materials of `material`."""
    from pygltflib import GLTF2

    g = GLTF2().load(src)
    blob = g.binary_blob()
    part = lambda v: blob[v.byteOffset or 0 : (v.byteOffset or 0) + v.byteLength]
    os.makedirs(f'{PRJ}/{SET}/{TEX}', exist_ok=True)
    gone = set()
    for i in g.images:
        data = part(g.bufferViews[i.bufferView])
        key = hashlib.md5(data).hexdigest()
        jpg = i.mimeType == 'image/jpeg'
        n = PICTURES.setdefault(key, f'{label}_{i.name}_{key[:6]}.{"jpg" if jpg else "png"}')
        gone.add(i.bufferView)
        i.uri = f'{up}{TEX}/{n}'
        i.bufferView = i.mimeType = None
        p = f'{PRJ}/{SET}/{TEX}/{n}'
        if not os.path.exists(p):
            open(p, 'wb').write(data)
            picture(
                f'{SET}/{TEX}/{n}',
                PICTURE.replace('mode=0\ncompress/lossy_quality=0.7', 'mode=1\ncompress/lossy_quality=0.92') if jpg else PICTURE,
            )
    pic = lambda t: os.path.basename(g.images[g.textures[t.index].source].uri)
    own = {
        m.name: material(
            m.name if m.name == 'hair' else kind or LIKE.get(m.name, m.name),
            pic(m.pbrMetallicRoughness.baseColorTexture),
            pic(m.normalTexture),
            pic(m.pbrMetallicRoughness.metallicRoughnessTexture),
            m.name == 'hair' or label in project.films(),
        )
        for m in g.materials
    }
    keep = [k for k in range(len(g.bufferViews)) if k not in gone]
    new = {k: j for j, k in enumerate(keep)}
    b = bytearray()
    for k in keep:
        v = g.bufferViews[k]
        d = part(v)
        b += b'\0' * (-len(b) % 4)
        v.byteOffset = len(b)
        b += d
    for a in g.accessors:
        a.bufferView = new[a.bufferView]
    g.bufferViews = [g.bufferViews[k] for k in keep]
    g.buffers[0].byteLength = len(b)
    g.set_binary_blob(bytes(b))
    g.save_binary(dst)
    return '_subresources=' + json.dumps({'materials': {k: {'use_external/enabled': True, 'use_external/path': v} for k, v in own.items()}})


def scene(a, src, label, glb, kind=None):
    """A model of the pack at the path a, with its import settings. Gives back its pictures."""
    os.makedirs(os.path.dirname(f'{PRJ}/{a}'), exist_ok=True)
    own = share(src, f'{PRJ}/{a}', label, os.path.relpath(SET, os.path.dirname(a)) + '/', kind)
    open(f'{PRJ}/{a}.import', 'w').write(
        '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
        + f'source_file="res://{a}"\n\n'
        + glb.replace('_subresources={}', own)
    )
    return a


def eyes(p, tones):
    """The body picture of a named character with other eyes: inside the iris each tone gives way to the new one of the same name."""
    (n,) = [n for n in PICTURES.values() if n.startswith(f'{p}_pilot_body_albedo')]
    a = cv2.imread(f'{PRJ}/{SET}/{TEX}/{n}', cv2.IMREAD_UNCHANGED).astype(float)
    m = cv2.imread(f'{ROOT}/work/look/iris_{p}.png', 0)[..., None] / 255
    C = project.face(p)['colors']
    order = sorted(('pupil', 'ring', 'iris_dark', 'iris', 'iris_light', 'light'), key=lambda k: sum(C[k]))
    new = [tones.get(k, C[k]) for k in order]
    light = a[..., :3].sum(2)
    b = np.stack([np.interp(light, [sum(C[k]) for k in order], [c[i] for c in new]) for i in (2, 1, 0)], -1)
    a[..., :3] = a[..., :3] * (1 - m) + b * m
    return n, a.round().astype(np.uint8)


def main(out, release=None):
    [shutil.rmtree(f'{PRJ}/{d}', ignore_errors=True) for d in ('assets', 'options')]
    os.makedirs(f'{PRJ}/{SET}/masks', exist_ok=True)
    res = []
    open(PRJ + '/project.godot', 'w').write(
        'config_version=5\n[application]\nconfig/name="ndiv_mod"\nconfig/features=PackedStringArray("4.7", "Forward Plus")\n[editor]\nexport/convert_text_resources_to_binary=false\n'
    )
    os.makedirs(PRJ + '/shaders', exist_ok=True)
    res += ['shaders/' + n + '.gdshader' for n in SHADERS]
    [open(f'{PRJ}/shaders/{n}.gdshader', 'w').write(shader(n)) for n in SHADERS]
    glb = params(
        KIT + '/apose_web_rigged.glb.import'
    ).replace(
        'meshes/generate_lods=true', 'meshes/generate_lods=false'
    )  # (no simplified meshes for small sizes on screen: 6k to 12k triangles don't need them, thin locks of hair stay whole, and the zip is 10 MB smaller)
    png = params(KIT + '/masks/apose_web_rigged_iris.png.import')
    films = project.films()
    for name, p, w, cap in project.exports():
        src, mask = project.glb(p, w, cap), ('iris_head_' if w and p in films else 'iris_') + p
        a = f'{SET}/{name}.glb'
        m = f'{SET}/masks/{name}_iris.png'
        os.makedirs(os.path.dirname(f'{PRJ}/{m}'), exist_ok=True)
        named = project.named(
            p
        )  # the game leaves the named characters as they are, without its own skin and hair shaders, so they carry the cel look themselves
        res.append(scene(a, f'{ROOT}/out/{src}', p, glb, 'jacket' if named else None))
        if named:
            continue  # (their eyes keep their colour)
        shutil.copy(f'{ROOT}/work/look/{mask}.png', f'{PRJ}/{m}')
        picture(m, png)
        res.append(m)
    cuts = {}
    shutil.copy(f'{ROOT}/tools/{BINDS}', f'{PRJ}/{BINDS}')
    W = 'assets/wardrobe/jackets/' + project.mod()['id']
    os.makedirs(f'{PRJ}/{W}', exist_ok=True)
    for j, p, pre in project.jackets():
        a = f'{W}/{pre}{j}.glb'
        res.append(
            scene(a, f'{ROOT}/out/{p}_jacket_{j}.glb', pre + j, glb.replace('import_script/path=""', f'import_script/path="res://{BINDS}"'))
        )
        cuts.setdefault('jacket_' + j, {})[pre] = 'res://' + a
    for i, name, p, w in project.switched():
        res.append(scene(f'options/{i}/{SET}/{name}.glb', f'{ROOT}/out/{project.glb(p, w, False)}', p, glb))
    for i, s in project.switches().items():
        for p, tones in s.get('eyes', {}).items():
            n, im = eyes(p, tones)
            a = f'options/{i}/{SET}/{TEX}/{n}'
            os.makedirs(os.path.dirname(f'{PRJ}/{a}'), exist_ok=True)
            cv2.imwrite(f'{PRJ}/{a}', im)
            picture(a)
            res.append(a)
    for c in [*CLIPS, RUN] if not release else []:
        os.makedirs(os.path.dirname(f'{PRJ}/{c}'), exist_ok=True)
        shutil.copy(f'{ROOT}/out/{os.path.basename(c)}', f'{PRJ}/{c}')
        open(f'{PRJ}/{c}.import', 'w').write(
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{c}"\n\n'
            + params(GAME + CLIPS[0] + '.import').replace(
                'import_as_skeleton_bones=false', f'import_as_skeleton_bones={str(c == RUN).lower()}'
            )
        )
        res.append(c)  # (the kit has one of them; the game imports all five alike)
    if not release:
        shutil.copytree(ROOT + '/out/dance', f'{PRJ}/{DANCE}')
    shutil.copy(ROOT + '/mod/mod.json', PRJ + '/mod.json')
    shutil.rmtree(PRJ + '/patches', ignore_errors=True)
    [
        shutil.copytree(f'{ROOT}/work/data/{d}', f'{PRJ}/{d}', dirs_exist_ok=True)
        for d in os.listdir(f'{ROOT}/work/data')
        if d in ('assets', 'patches', 'options')
    ]
    if cuts:
        json.dump(
            {'items': {'__merge_by_id': [{'id': i, 'cuts': c} for i, c in cuts.items()]}},
            open(f'{PRJ}/patches/{project.mod()["id"]}/data/wardrobe.json', 'w'),
            indent=1,
        )
    res += [f'{SET}/{TEX}/{n}' for n in sorted(PICTURES.values())]
    files = ', '.join(f'"res://{r}"' for r in res)
    open(PRJ + '/export_presets.cfg', 'w').write(
        f'[preset.0]\n\nname="mod"\nplatform="Windows Desktop"\nrunnable=false\nexport_filter="resources"\nexport_files=PackedStringArray({files})\ninclude_filter="mod.json,assets/wardrobe/*.json,assets/anim/dance/*.json,patches/*.json,options/*.json"\nexclude_filter=""\nexport_path=""\n\n[preset.0.options]\n\ntexture_format/s3tc_bptc=true\n'
    )
    run = lambda *a: subprocess.run(['nice', '-n', '10', 'godot', '--headless', '--path', PRJ, *a], capture_output=True, text=True)
    r = run('--import')
    e = [l for l in (r.stdout + r.stderr).splitlines() if 'ERROR' in l or 'WARNING' in l]
    print('import', r.returncode, *e[:8], sep='\n  ')
    tmp = PRJ + '/../export.zip'
    with open(tempfile.gettempdir() + '/packtmp.lock', 'w') as lock:
        # Godot writes every export on a computer to the same /tmp/packtmp first, so two at once spoil each other
        fcntl.flock(lock, fcntl.LOCK_EX)
        r = run('--export-pack', 'mod', tmp)
    e = [l for l in (r.stdout + r.stderr).splitlines() if 'ERROR' in l]
    print('export', r.returncode, *e[:8], sep='\n  ')
    with zipfile.ZipFile(tmp) as z:
        if bad := z.testzip():
            sys.exit(f'the export is broken at {bad}: did another Godot export run at the same time?')
    # keep only the assets and mod.json; the project's own settings must not travel with the mod
    keep = lambda n: (
        n == 'mod.json'
        or n.startswith(('assets/', 'options/', 'patches/', 'shaders/'))
        or n.startswith('.godot/imported/')
        or n.startswith('.godot/exported/')
    )
    with zipfile.ZipFile(tmp) as z, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as o:
        # What Godot made of a switch's files goes into the switch's folder too, where the game looks for it. A model with another wig takes
        # the very place of the model it replaces. Another outfit only changes where the game's name points to. So a switch for hair and one for an outfit work together.
        at = lambda n: re.search(r'res://(\.godot/imported/[^"]+)', z.read(n + '.import').decode())[1]
        folder = lambda n: n[: n.index('/', 8) + 1]
        wigs = [(f'options/{i}/', f'{SET}/{name}.glb') for i, name, _, _ in project.switched()]
        place = {at(i + a): i + at(a) for i, a in wigs}
        place |= {i + a + '.import': None for i, a in wigs}
        for n in z.namelist():
            if n.startswith('options/') and n not in place:
                place |= {f: folder(n) + f for f in re.findall(r'res://(\.godot/imported/[^"]+)', z.read(n).decode())}
        for i, name, shown, p in project.redressed():
            o.writestr(f'options/{i}/{SET}/{name}.glb.import', z.read(f'{SET}/{shown}.glb.import'))
            o.writestr(f'options/{i}/{SET}/masks/{name}_iris.png.import', z.read(f'{SET}/masks/{shown}_iris.png.import'))
        for n in z.namelist():
            if n in place and not place[n]:
                continue
            if keep(n):
                o.writestr(place.get(n, n), z.read(n))
            else:
                print('  left out', n)
        if release:
            with zipfile.ZipFile(release) as r:
                [
                    o.writestr(n, r.read(n))
                    for n in r.namelist()
                    if n.startswith(
                        ('assets/quaternius/', 'assets/anim/', 'assets/chibi_anim/', '.godot/imported/UAL', '.godot/imported/run_m')
                    )
                ]
        o.write(ROOT + '/mod/README.txt', 'README.txt')
        o.write(ROOT + '/LICENSE-CODE-GPL-3.0.txt', 'LICENSE-CODE-GPL-3.0.txt')  # (the shaders come from the game's code)
    with zipfile.ZipFile(out) as z:
        have = set(z.namelist())
        put = {f'options/{i}/{SET}/{name}.glb' for i, name, _, _ in project.switched()}
        lost = [r for r in res if r + '.import' not in have and r not in have and r not in put]
        if lost:
            os.remove(out)
            sys.exit('missing in the mod: ' + ', '.join(lost))
    with zipfile.ZipFile(out) as z:
        print(out, os.path.getsize(out) // 1024, 'KB')
        [print('  ', i.file_size, i.filename) for i in z.infolist()]


if __name__ == '__main__':
    main(*map(os.path.abspath, sys.argv[1:3]))
