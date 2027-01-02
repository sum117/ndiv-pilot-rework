# Characters with a name

Capt. Kurenai, Col. Kuze and Lt. Yashiro wear our bodies with a face, hair and clothes of their own. The game keeps one model for each of them:

| Character | File in `assets/pilots/set4/` | Sources |
|---|---|---|
| Capt. Kurenai | `kurenai_coat_rigged.glb` | `pilots/female/kurenai.json`, `hair_kurenai.json` |
| Col. Kuze | `kuze_rigged.glb` | `pilots/male/kuze.json`, `hair_kuze.json` |
| Lt. Yashiro | `yashiro_rigged.glb` | `pilots/female/yashiro.json`, `hair_yashiro.json` |

Lt. Tachibana has no file of her own. The game dresses her as a normal pilot, so a mod cannot give her a model.

## One file per character

`pilots/<body>/<character>.json` holds only what differs from the pilots of that body.

| Block | Content | Tool |
|---|---|---|
| `outfit` | `of` names the outfit it starts from, `game` the file it replaces, `cut` a modelled front to take off | `build_body`, `tailor` |
| `paint` | colours and marks | `color`, `marks` |
| `face` | the curves that differ from `face.json`: brows, eyes, mouth, scars, lines | `face` |
| `trim` | loose parts in metres on the T-pose. `both` repeats a part on the other side. An outfit in `body.json` can list them too | `trim` |
| `suit` | the same blocks for the suit under a coat | |
| `coat` | the coat: waist, tails, collar, lines, folds, buttons | `coat` |

`outfit.head_shape` gives a character a skull or jaw of their own: a list of soft pulls on the shared head, each with `at` and `size` (metres, x y z) and `move`. x counts from the middle, so both sides move alike. Kuze's long face and jaw are six of them, fitted to the outline of his front and his side drawing together. One view is not enough: after the portrait alone the jaw came out too weak, and then too boxy. The corner of his jaw sits at the depth of the ear lobe, 64 mm from the middle, and the edge narrows from there to 24 mm at the chin. Move the mouth and the lines below the nose along with the jaw. The painted shadow has to follow the new edge, or the jaw still reads like the old one: `head.shadow` in the character's `face` gives its upper border by depth (`top_by_z`) and its lower one by the angle round the neck (`bottom_by_angle`). Let it drop right at the corner of the mesh and go up to the ear lobe behind it: a part of the back of the jaw without paint shows as a grey smudge under the mod's light. `z` there counts without `head_dz`. Do not draw the edge as a line: at the side of the head the picture is too coarse and the line breaks into dots. `steep` keeps the border evenly soft where it drops down behind the ear, and `ear.soft` does the same for the shadow in the ear.

Body and proportions stay those of our pilots. Look at the official portrait for the face and the hair, and at the game's own model for the clothes.

## What is different from a pilot

- The game leaves these models as they are. It puts no skin or hair shader on them and changes no colour. `pack_mod.py` gives them the cel shader as a material.
- They take part in the game's scenes: the office, the classroom, the briefing, the intro, the funeral. Test them there.

## Cloth that swings

The game gives every bone chain named `coat_<name>_1`, `coat_<name>_2`, `coat_<name>_3` a spring, with gravity and with collisions against thighs and calves (`scripts/set4_pilot.gd`, `_coat_springs`). `coat.py` hangs the tails on such chains. More bones may hang between `_1` and `_3` (`_2a`, `_2b`, `_2c`): the game takes the whole chain, and a long tail folds better with them. `tails.joints` and `tails.inside` in the character's file say where they sit. No code is needed in the mod.

The game has no collision for boots. In a walk the tails stay clear of them. In a jog, the boot that swings back shows through the cloth for a frame or two in each stride. Kurenai walks almost all the time, so her coat is made for the walk.

`gamelook` and the reels of `clip_run` don't show the springs. Look at the coat in the game.

## Look at them

```
./py tools/export_glb.py female_kurenai out/female_kurenai_kurenai.glb female_hair_kurenai
./py tools/celview.py look.png "room;out/female_kurenai_kurenai.glb;20,4;0,1.6,0,.62"
```
