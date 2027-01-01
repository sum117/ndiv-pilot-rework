"""Imports the finished pilots with Godot and packs an asset-only mod zip.
pack_mod.py out/mod.zip [RELEASE.zip]      with a release of this mod, its clips are used as they are (for a build without the Mixamo files)"""

import sys, os, re, json, struct, hashlib, shutil, subprocess, zipfile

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
MANIFEST = '.stage_manifest.json'
_DEST_RE = re.compile(r'res://(\.godot/imported/[^"]+)')


def _sync_bytes(path, data):
    """Writes data only when path is missing or its bytes differ, keeping mtime intact for Godot's incremental importer."""
    if os.path.exists(path) and os.path.getsize(path) == len(data):
        with open(path, 'rb') as f:
            if f.read() == data:
                return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)
    return True


def _sync_text(path, text):
    return _sync_bytes(path, text.encode('utf-8'))


def _sync_file(src, dst):
    with open(src, 'rb') as f:
        return _sync_bytes(dst, f.read())


def _import_valid(imp_path):
    """True when an existing Godot-rewritten .import file points to imported artifacts that still exist."""
    if not os.path.exists(imp_path):
        return False
    txt = open(imp_path, encoding='utf-8', errors='replace').read()
    dests = _DEST_RE.findall(txt)
    return bool(dests) and all(os.path.exists(os.path.join(PRJ, d)) for d in dests)


def _sync_import(rel_asset, imp_text, prev_manifest, next_manifest, extra=''):
    imp_rel = rel_asset + '.import'
    imp_path = os.path.join(PRJ, imp_rel)
    h = hashlib.sha256((imp_text + extra).encode('utf-8')).hexdigest()
    next_manifest[imp_rel] = h
    if prev_manifest.get(imp_rel) == h and _import_valid(imp_path):
        return False
    return _sync_text(imp_path, imp_text)


def shader(name):
    return open(f'{ROOT}/shaders/{name}.gdshader').read().replace('//{toon}\n', open(f'{ROOT}/shaders/toon.gdshaderinc').read())


def params(path, drop=()):
    t = open(path).read()
    t = t[t.index('[params]') :]
    return re.sub(r'import_script/path=.*', 'import_script/path=""', t)


def material(kind, albedo, normal, orm, keep_files):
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
    rel = f'{SET}/{n}'
    keep_files.add(rel)
    _sync_text(
        f'{PRJ}/{rel}',
        f'[gd_resource type="{head}" format=3]\n\n' + '\n'.join(r) + '\n\n[resource]\n' + ''.join(f'{k} = {x}\n' for k, x in v.items()),
    )
    return f'res://{rel}'


def _pack_glb(g, blob):
    j = json.dumps(g, separators=(',', ':')).encode('utf-8')
    j += b' ' * (-len(j) % 4)
    b = bytes(blob) + b'\x00' * (-len(blob) % 4)
    total = 12 + 8 + len(j) + 8 + len(b)
    return struct.pack('<4sII', b'glTF', 2, total) + struct.pack('<II', len(j), 0x4E4F534A) + j + struct.pack('<II', len(b), 0x004E4942) + b


def share(src, rel_dst, label, prev_manifest, next_manifest, keep_files, seen_pics, up=''):
    """Copies a GLB and moves its pictures into files of their own. Equal pictures become one file: every hairstyle of a pilot uses the same body picture. Returns the import settings that give its surfaces the materials of `material`."""
    raw = open(src, 'rb').read()
    jlen, _ = struct.unpack('<II', raw[12:20])
    g = json.loads(raw[20 : 20 + jlen])
    blen, _ = struct.unpack('<II', raw[20 + jlen : 28 + jlen])
    blob = raw[28 + jlen : 28 + jlen + blen]
    part = lambda v: blob[v.get('byteOffset', 0) : v.get('byteOffset', 0) + v['byteLength']]
    os.makedirs(f'{PRJ}/{SET}/{TEX}', exist_ok=True)
    gone = set()
    bvs = g.get('bufferViews', [])
    for img in g.get('images', []):
        bv_idx = img['bufferView']
        data = part(bvs[bv_idx])
        key = hashlib.md5(data).hexdigest()
        jpg = img.get('mimeType') == 'image/jpeg'
        n = PICTURES.setdefault(key, f'{label}_{img.get("name", "img")}_{key[:6]}.{"jpg" if jpg else "png"}')
        gone.add(bv_idx)
        img['uri'] = f'{up}{TEX}/{n}'
        img.pop('bufferView', None)
        img.pop('mimeType', None)
        a = f'{SET}/{TEX}/{n}'
        keep_files.add(a)
        keep_files.add(a + '.import')
        if n not in seen_pics:
            seen_pics.add(n)
            _sync_bytes(f'{PRJ}/{a}', data)
            imp_txt = (
                '[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n[deps]\n\n'
                + f'source_file="res://{a}"\n\n'
                + (PICTURE.replace('mode=0\ncompress/lossy_quality=0.7', 'mode=1\ncompress/lossy_quality=0.92') if jpg else PICTURE)
            )
            _sync_import(a, imp_txt, prev_manifest, next_manifest)
    images = g.get('images', [])
    textures = g.get('textures', [])
    pic = lambda t: os.path.basename(images[textures[t['index']]['source']]['uri'])
    own = {
        m['name']: material(
            m['name'],
            pic(m['pbrMetallicRoughness']['baseColorTexture']),
            pic(m['normalTexture']),
            pic(m['pbrMetallicRoughness']['metallicRoughnessTexture']),
            keep_files,
        )
        for m in g.get('materials', [])
    }
    keep = [k for k in range(len(bvs)) if k not in gone]
    new = {k: j for j, k in enumerate(keep)}
    b = bytearray()
    new_bvs = []
    for k in keep:
        v = dict(bvs[k])
        d = part(v)
        b += b'\0' * (-len(b) % 4)
        v['byteOffset'] = len(b)
        b += d
        new_bvs.append(v)
    for a in g.get('accessors', []):
        if 'bufferView' in a and a['bufferView'] is not None:
            a['bufferView'] = new[a['bufferView']]
    g['bufferViews'] = new_bvs
    if g.get('buffers'):
        g['buffers'][0]['byteLength'] = len(b)
    keep_files.add(rel_dst)
    _sync_bytes(f'{PRJ}/{rel_dst}', _pack_glb(g, b))
    return '_subresources=' + json.dumps({'materials': {k: {'use_external/enabled': True, 'use_external/path': v} for k, v in own.items()}})


def _prune_stale(keep_files):
    """Removes files from staged directories that are no longer part of the mod, plus their orphaned imported artifacts."""
    for top in ('assets', 'patches', 'shaders'):
        root = os.path.join(PRJ, top)
        if not os.path.isdir(root):
            continue
        for cur, _, files in os.walk(root, topdown=False):
            for fn in files:
                full = os.path.join(cur, fn)
                rel = os.path.relpath(full, PRJ).replace(os.sep, '/')
                if rel not in keep_files:
                    if rel.endswith('.import'):
                        txt = open(full, encoding='utf-8', errors='replace').read()
                        for d in _DEST_RE.findall(txt):
                            p = os.path.join(PRJ, d)
                            if os.path.exists(p):
                                os.remove(p)
                    os.remove(full)
            if cur != root and not os.listdir(cur):
                os.rmdir(cur)


def main(out, release=None):
    PICTURES.clear()
    manifest_path = os.path.join(PRJ, MANIFEST)
    prev_manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    next_manifest = {}
    keep_files = set()
    seen_pics = set()
    os.makedirs(f'{PRJ}/{SET}/masks', exist_ok=True)
    res = []
    _sync_text(
        PRJ + '/project.godot',
        'config_version=5\n[application]\nconfig/name="ndiv_mod"\nconfig/features=PackedStringArray("4.7", "Forward Plus")\n[editor]\nexport/convert_text_resources_to_binary=false\n',
    )
    os.makedirs(PRJ + '/shaders', exist_ok=True)
    for n in SHADERS:
        rel = 'shaders/' + n + '.gdshader'
        res.append(rel)
        keep_files.add(rel)
        _sync_text(f'{PRJ}/{rel}', shader(n))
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
        own = share(f'{ROOT}/out/{src}', a, p, prev_manifest, next_manifest, keep_files, seen_pics)
        keep_files.update((a + '.import', m, m + '.import'))
        _sync_file(f'{ROOT}/work/look/{mask}.png', f'{PRJ}/{m}')
        _sync_import(
            a,
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{a}"\n\n'
            + glb.replace('_subresources={}', own),
            prev_manifest,
            next_manifest,
        )
        _sync_import(
            m,
            '[remap]\n\nimporter="texture"\ntype="CompressedTexture2D"\n\n[deps]\n\n' + f'source_file="res://{m}"\n\n' + png,
            prev_manifest,
            next_manifest,
        )
        res += [a, m]
    cuts = {}
    binds_bytes = open(f'{ROOT}/tools/{BINDS}', 'rb').read()
    binds_hash = hashlib.sha256(binds_bytes).hexdigest()
    _sync_bytes(f'{PRJ}/{BINDS}', binds_bytes)
    W = 'assets/wardrobe/jackets/' + project.mod()['id']
    os.makedirs(f'{PRJ}/{W}', exist_ok=True)
    for j, p, pre in project.jackets():
        a = f'{W}/{pre}{j}.glb'
        own = share(
            f'{ROOT}/out/{p}_jacket_{j}.glb', a, pre + j, prev_manifest, next_manifest, keep_files, seen_pics, '../../../pilots/set4/'
        )
        keep_files.add(a + '.import')
        _sync_import(
            a,
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{a}"\n\n'
            + glb.replace('_subresources={}', own).replace('import_script/path=""', f'import_script/path="res://{BINDS}"'),
            prev_manifest,
            next_manifest,
            extra=binds_hash,
        )
        res.append(a)
        cuts.setdefault('jacket_' + j, {})[pre] = 'res://' + a
    clip_params = params(GAME + CLIPS[0] + '.import') if not release else ''
    for c in CLIPS if not release else []:
        keep_files.update((c, c + '.import'))
        _sync_file(f'{ROOT}/out/{os.path.basename(c)}', f'{PRJ}/{c}')
        _sync_import(
            c,
            '[remap]\n\nimporter="scene"\nimporter_version=1\ntype="PackedScene"\n\n[deps]\n\n'
            + f'source_file="res://{c}"\n\n'
            + clip_params,
            prev_manifest,
            next_manifest,
        )
        res.append(c)  # (the kit has one of them; the game imports all five alike)
    if not release and os.path.isdir(ROOT + '/out/dance'):
        for cur, _, files in os.walk(ROOT + '/out/dance'):
            for fn in files:
                src_p = os.path.join(cur, fn)
                rel = os.path.join(DANCE, os.path.relpath(src_p, ROOT + '/out/dance')).replace(os.sep, '/')
                keep_files.add(rel)
                _sync_file(src_p, f'{PRJ}/{rel}')
    _sync_file(ROOT + '/mod/mod.json', PRJ + '/mod.json')
    for d in ('assets', 'patches'):
        src_root = f'{ROOT}/work/data/{d}'
        if not os.path.isdir(src_root):
            continue
        for cur, _, files in os.walk(src_root):
            for fn in files:
                src_p = os.path.join(cur, fn)
                rel = os.path.join(d, os.path.relpath(src_p, src_root)).replace(os.sep, '/')
                keep_files.add(rel)
                _sync_file(src_p, f'{PRJ}/{rel}')
    if cuts:
        rel = f'patches/{project.mod()["id"]}/data/wardrobe.json'
        keep_files.add(rel)
        _sync_text(f'{PRJ}/{rel}', json.dumps({'items': {'__merge_by_id': [{'id': i, 'cuts': c} for i, c in cuts.items()]}}, indent=1))
    _prune_stale(keep_files)
    _sync_text(manifest_path, json.dumps(next_manifest, sort_keys=True))
    res += [f'{SET}/{TEX}/{n}' for n in sorted(PICTURES.values())]
    files = ', '.join(f'"res://{r}"' for r in res)
    _sync_text(
        PRJ + '/export_presets.cfg',
        f'[preset.0]\n\nname="mod"\nplatform="Windows Desktop"\nrunnable=false\nexport_filter="resources"\nexport_files=PackedStringArray({files})\ninclude_filter="mod.json,assets/wardrobe/*.json,assets/anim/dance/*.json,patches/*.json"\nexclude_filter=""\nexport_path=""\n\n[preset.0.options]\n\ntexture_format/s3tc_bptc=true\n',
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
