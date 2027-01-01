"""Imports the finished pilots with Godot and packs an asset-only mod zip.
pack_mod.py out/mod.zip [RELEASE.zip]      with a release of this mod, its clips are used as they are (for a build without the Mixamo files)"""

import sys, os, re, json, hashlib, shutil, subprocess, zipfile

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
DANCE = 'assets/anim/dance'
BINDS = 'jacket_binds.gd'  # (the jackets' import script)
SHADERS = ['set4_skin', 'set4_hair_tint']  # (the game's own two, with the pilots' cel light added)


def shader(name):
    return open(f'{ROOT}/shaders/{name}.gdshader').read().replace('//{toon}\n', open(f'{ROOT}/shaders/toon.gdshaderinc').read())


def params(path, drop=()):
    t = open(path).read()
    t = t[t.index('[params]') :]
    return re.sub(r'import_script/path=.*', 'import_script/path=""', t)


def material(kind, albedo, normal, orm):
    """The cel look as a material file. The game itself puts its skin and hair shaders on a pilot in the rooms, but only over a plain material, so bodies and hair get Godot's own toon light, for the screens that show them without those shaders. Nothing touches a jacket: it carries the shader itself."""
    f = [f'res://{SET}/{TEX}/{n}' for n in (albedo, normal, orm)]
    n = f'{TEX}/{os.path.splitext(albedo)[0]}_{hashlib.md5("".join(f).encode()).hexdigest()[:4]}.tres'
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
    open(f'{PRJ}/{SET}/{n}', 'w').write(
        f'[gd_resource type="{head}" format=3]\n\n' + '\n'.join(r) + '\n\n[resource]\n' + ''.join(f'{k} = {x}\n' for k, x in v.items())
    )
    return f'res://{SET}/{n}'


def share(src, dst, label, up=''):
    """Copies a GLB and moves its pictures into files of their own. Equal pictures become one file: every hairstyle of a pilot uses the same body picture. Returns the import settings that give its surfaces the materials of `material`."""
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
            a = f'{SET}/{TEX}/{n}'
            open(p + '.import', 'w').write(
                '[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n[deps]\n\n'
                + f'source_file="res://{a}"\n\n'
                + (PICTURE.replace('mode=0\ncompress/lossy_quality=0.7', 'mode=1\ncompress/lossy_quality=0.92') if jpg else PICTURE)
            )
    pic = lambda t: os.path.basename(g.images[g.textures[t.index].source].uri)
    own = {
        m.name: material(
            m.name, pic(m.pbrMetallicRoughness.baseColorTexture), pic(m.normalTexture), pic(m.pbrMetallicRoughness.metallicRoughnessTexture)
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


def main(out, release=None):
    shutil.rmtree(PRJ + '/assets', ignore_errors=True)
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
    for name, p, w, cap in project.exports():
        src, mask = project.glb(p, w, cap), 'iris_' + p
        a = f'{SET}/{name}.glb'
        m = f'{SET}/masks/{name}_iris.png'
        own = share(f'{ROOT}/out/{src}', f'{PRJ}/{a}', p)
        shutil.copy(f'{ROOT}/work/look/{mask}.png', f'{PRJ}/{m}')
        open(f'{PRJ}/{a}.import', 'w').write(
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{a}"\n\n'
            + glb.replace('_subresources={}', own)
        )
        open(f'{PRJ}/{m}.import', 'w').write(
            '[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n[deps]\n\n' + f'source_file="res://{m}"\n\n' + png
        )
        res += [a, m]
    cuts = {}
    shutil.copy(f'{ROOT}/tools/{BINDS}', f'{PRJ}/{BINDS}')
    W = 'assets/wardrobe/jackets/' + project.mod()['id']
    os.makedirs(f'{PRJ}/{W}', exist_ok=True)
    for j, p, pre in project.jackets():
        a = f'{W}/{pre}{j}.glb'
        own = share(f'{ROOT}/out/{p}_jacket_{j}.glb', f'{PRJ}/{a}', pre + j, '../../../pilots/set4/')
        open(f'{PRJ}/{a}.import', 'w').write(
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{a}"\n\n'
            + glb.replace('_subresources={}', own).replace('import_script/path=""', f'import_script/path="res://{BINDS}"')
        )
        res.append(a)
        cuts.setdefault('jacket_' + j, {})[pre] = 'res://' + a
    for c in CLIPS if not release else []:
        os.makedirs(os.path.dirname(f'{PRJ}/{c}'), exist_ok=True)
        shutil.copy(f'{ROOT}/out/{os.path.basename(c)}', f'{PRJ}/{c}')
        open(f'{PRJ}/{c}.import', 'w').write(
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{c}"\n\n'
            + params(GAME + CLIPS[0] + '.import')
        )
        res.append(c)  # (the kit has one of them; the game imports all five alike)
    if not release:
        shutil.copytree(ROOT + '/out/dance', f'{PRJ}/{DANCE}')
    shutil.copy(ROOT + '/mod/mod.json', PRJ + '/mod.json')
    shutil.rmtree(PRJ + '/patches', ignore_errors=True)
    [shutil.copytree(f'{ROOT}/work/data/{d}', f'{PRJ}/{d}', dirs_exist_ok=True) for d in ('assets', 'patches')]
    if cuts:
        json.dump(
            {'items': {'__merge_by_id': [{'id': i, 'cuts': c} for i, c in cuts.items()]}},
            open(f'{PRJ}/patches/{project.mod()["id"]}/data/wardrobe.json', 'w'),
            indent=1,
        )
    res += [f'{SET}/{TEX}/{n}' for n in sorted(PICTURES.values())]
    files = ', '.join(f'"res://{r}"' for r in res)
    open(PRJ + '/export_presets.cfg', 'w').write(
        f'[preset.0]\n\nname="mod"\nplatform="Windows Desktop"\nrunnable=false\nexport_filter="resources"\nexport_files=PackedStringArray({files})\ninclude_filter="mod.json,assets/wardrobe/*.json,assets/anim/dance/*.json,patches/*.json"\nexclude_filter=""\nexport_path=""\n\n[preset.0.options]\n\ntexture_format/s3tc_bptc=true\n'
    )
    run = lambda *a: subprocess.run(['nice', '-n', '10', 'godot', '--headless', '--path', PRJ, *a], capture_output=True, text=True)
    r = run('--import')
    e = [l for l in (r.stdout + r.stderr).splitlines() if 'ERROR' in l or 'WARNING' in l]
    print('import', r.returncode, *e[:8], sep='\n  ')
    tmp = PRJ + '/../export.zip'
    r = run('--export-pack', 'mod', tmp)
    e = [l for l in (r.stdout + r.stderr).splitlines() if 'ERROR' in l]
    print('export', r.returncode, *e[:8], sep='\n  ')
    # keep only the assets and mod.json; the project's own settings must not travel with the mod
    keep = lambda n: (
        n == 'mod.json'
        or n.startswith(('assets/', 'patches/', 'shaders/'))
        or n.startswith('.godot/imported/')
        or n.startswith('.godot/exported/')
    )
    with zipfile.ZipFile(tmp) as z, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as o:
        for n in z.namelist():
            if keep(n):
                o.writestr(n, z.read(n))
            else:
                print('  left out', n)
        if release:
            with zipfile.ZipFile(release) as r:
                [
                    o.writestr(n, r.read(n))
                    for n in r.namelist()
                    if n.startswith(('assets/quaternius/', 'assets/anim/', '.godot/imported/UAL'))
                ]
        o.write(ROOT + '/mod/README.txt', 'README.txt')
        o.write(ROOT + '/LICENSE-CODE-GPL-3.0.txt', 'LICENSE-CODE-GPL-3.0.txt')  # (the two shaders are the game's code)
    with zipfile.ZipFile(out) as z:
        have = set(z.namelist())
        lost = [r for r in res if r + '.import' not in have and r not in have]
        if lost:
            os.remove(out)
            sys.exit('missing in the mod: ' + ', '.join(lost))
    with zipfile.ZipFile(out) as z:
        print(out, os.path.getsize(out) // 1024, 'KB')
        [print('  ', i.file_size, i.filename) for i in z.infolist()]


if __name__ == '__main__':
    main(*map(os.path.abspath, sys.argv[1:3]))
