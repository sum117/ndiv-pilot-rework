# How it works

From drawings and raw meshes to the zip, step by step.

Drawings and a Tripo mesh go in. A mod zip that the game accepts comes out. Nothing is painted, sculpted or posed by hand: every choice is a number in a JSON file.

```
./build.py                                 # everything, only what changed is built again
./build.py work/look/atlas_female_casual.png    # one target
./build.py -t targets                      # list them
./py tools/<x>.py …                        # Python with libigl and fast_simplification, for anything that uses skin weights or jackets
```

What it needs is in [CONTRIBUTING.md](../CONTRIBUTING.md). A full build takes 4 to 15 minutes. The same files always give the same models, byte for byte.

## What goes in

| Path | Content |
|---|---|
| `pilots/<body>/mesh/*.fbx` | Tripo Smart Mesh exports: base, outfits, wigs |
| `pilots/<body>/refs/<outfit>/` | front, back, left_side, right_side drawing, 1024 px. `X px = 511.5 + 502.2 x`, `y px = 973.5 - 502.2 y`, metres |
| `pilots/<body>/refs/jacket_<style>/` | the same body wearing each jacket: front, back, left_side |
| `pilots/<body>/body.json` | height, joints, shoulder, neck, wigs, jackets, one entry per outfit |
| `pilots/<body>/paint.json` | per outfit: tones per material, accents, `marks`, small corrections |
| `pilots/<body>/face.json` | the face as curves in millimetres, the shadow lines of head and neck |
| `pilots/<body>/hair_<style>.json` | place on the skull, outline, strand flow, colour |
| `pilots/<body>/<outfit>.json` | an outfit with a file of its own, listed in `files` of `body.json`: `outfit`, `paint`, `trim` |
| `pilots/<body>/<character>.json` | the same with a face and a wig, for a character with a name: [characters.md](characters.md) |
| `jackets/<style>.json` | cut, collar, layers. All styles inherit from `bomber` |
| `config/body_defaults.json` | what bodies share |
| `config/switches.json` | what each switch under MOD SETTINGS puts in: a wig in the place of a hairstyle (`hair`), an outfit in the place of another (`outfit`), or other eye colours for a named character (`eyes`). Switches for hair and for outfits work together. Names and hints are in `mod/mod.json` |
| `config/clips.json` | which game clip is replaced by which source |
| `source/quaternius/` | the game's five clip libraries as they are in its public source (`assets/quaternius/`): the base of every fitted clip |
| `source/mixamo/` | the Mixamo clips without skin. Not in this repository: Adobe lets a game use them, but the files may not be passed on |

A pilot id is `<body>_<outfit>`, a wig id `<body>_hair_<style>`.

## Steps

1. `fbx2npz.py` turns each FBX into arrays: 1.0 high, soles at 0, front towards +Z.
2. `build_body.py` (Blender) puts one shared head on every outfit, labels the parts, unwraps, fits joints and weights. `round_off.py` splits coarse edges so outlines are round.
   - `reshape` in `body.json` moves a raised part to where the drawing has it. The game lights the edges of the real shape, so paint alone cannot hide the difference.
   - Weights come from bone heat, which needs one closed solid. When more than 5 % of the points lie outside the largest piece (separate trousers, boots, skirt), all pieces are fused first. Without that the legs stay still while the hips move. Bone heat leaves out points that see no bone, such as the top of a raised shoulder pad. They take the weights around them.
   - A piece that comes out of the unwrap much longer than it is on the body is unwrapped again in another way. One bad piece would shrink all the others.
   - `sleeve_head` lets the top of a tailored sleeve run in one falling line, or a jacket shoulder puffs up when the arms come down.
3. `paint.py` reads the four drawings: brightness and material maps, outline removed, drawing warped until its silhouette equals the mesh's. A texel takes its value from the drawing that sees it best.
4. `color.py` turns brightness into a few flat tones per material. Shadows on head and neck are curves from `face.json`, not read from the drawing. `marks.py` draws stripes and lamps of constant width on the surface, both halves from the right half of the drawing: small marks in a drawing are never even enough to copy. Its `patches` are medal ribbons, its `badges` flags and rank marks.
   - Rules in `paint.json` for what brightness cannot tell apart: `only_in` limits a colour to boxes on the body (gold only where buttons and badges are), `cuffs` gives shirt cuffs a straight edge, `counts` drops specks below a size, per accent colour. `inner_leg` evens out the inside of the legs. Its `soft_front` gives the front half of the dark band between the legs a middle tone, because from the front it read as a wet patch. Do not take the band away: without it, and without the shade under the `seat`, the jeans look flat. `seat` draws the fold under each cheek as a curve, with shade on the underside and a line that thins out.
5. `face.py` draws eyes, brows, nose, mouth from curves. The iris is a separate mask, the game tints it.
6. `paint_hair.py` paints each wig and places it on the skull: [hair.md](hair.md).
7. `rig.py` and `shoulder.py` lower the arms from the T-pose to the game's A-pose. The shoulder is reshaped as a solid, so armpit and deltoid keep their volume: [body-shape.md](body-shape.md).
8. `under.py` makes the suit that is worn under a jacket: the hard armour that the jacket hides is drawn in to a slimmer body ([jackets.md](jackets.md#suits-under-a-jacket)). `tuck.py` keeps the wrists at their width when the game makes the arms thin inside a sleeve.
9. `jacket.py` with `jacket_drawing.py` makes each jacket: [jackets.md](jackets.md). `redraw.py` gives finished clothes their clean surface: [redrawing-clothes.md](redrawing-clothes.md).
10. `trim.py` and `coat.py` make the belts, buttons, medals, headset and coat of a character with a name: [characters.md](characters.md).
11. `fit_data.py`, `grasp.py`, `holds.py` fit glasses, hats and props. `clip_fit.py` and `clip_library.py` fit the game's clips to the bodies: [animations.md](animations.md).
12. `comms_face.py` gives the head of each hardsuit a picture of its own, with the drawn eyes and mouths for the radio: [comms-camera.md](comms-camera.md).
13. `export_glb.py` writes the GLB in the game's layout. `pack_mod.py` writes the material files, imports everything with Godot and zips assets, data and shaders, no scripts.
