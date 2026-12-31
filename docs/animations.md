# Animations

How the clips are fitted to both bodies. [animation-list.md](animation-list.md) has every clip the game plays, [animation-limits.md](animation-limits.md) what a mod can't change.

The game plays 25 clips on our pilots from five libraries (`assets/quaternius/…`: `UAL1_Standard`, `UAL2`, `UAL_Hand`, `UAL_Smoke`, `UAL_Drill`) and one dance file (`assets/anim/dance/sprint.json`) on every pilot, women, men and the named cast. There is one file per library for all of them, so a clip has to fit both bodies and every outfit. `config/clip_cases.json` lists each case the game plays, with who plays it. `config/clips.json` says for each clip where it comes from: a Mixamo clip (`mixamo`) or the game's own.

A clip sets the direction of each bone. A body with wide hips and narrow shoulders gets its hands pushed into the hips by a clip made for another body. That is why every clip is fitted, also the ones that stay the game's own.

`./build.py out/UAL1_Standard.glb` builds all of them in about two minutes:

1. `mixamo2npz.py` reads the FBX, `clip_pose.py` knows what the game does to a clip before it shows it (collarbones 60 % to the rest pose, head back 25 degrees, idle and seat with a calmer trunk and slower) and can undo it. So the pose that is wanted is the pose that is seen.
2. `clip_fit.py` puts the clip on the game's own skeleton and then, on all bodies at once:
   - keeps the upper arm at most 45 degrees behind the chest, softly from 26, with a quarter of a large swing in the collarbone;
   - turns the arms out of trunk, thighs, skirt, face and each other (`push`: smooth in time, the same turn for everybody);
   - gives half of a hand's twist above 25 degrees to the forearm, and most of a forearm's twist above 30 to the upper arm;
   - keeps an upper arm within about 55 degrees of turn round its own axis, or the shoulder pinches like a sweet wrapper: the elbow goes round the line from shoulder to wrist (`swivel`), and `push` treats 53 degrees, and 65 in the forearm, as a wall;
   - puts the soles on the floor, holds a planted foot still at the speed of the game (`ground`, m/s on a pilot 1.84 m tall), and lifts the other foot over the floor.
3. `clip_library.py` writes the libraries. Names stay. Clips that never play on our pilots stay as they were, also the four with the rifle (`Drill_Port`, `Drill_Present`, `Drill_Aim`, `Drill_Fire`): only the game's own soldier carries it.

What a clip may ask for in `config/clips.json`: `part` (seconds of the source), `yaw` (degrees, or `front`), `head_pitch`, `chest`, `own_length`, `blend`, `floor` (`stand`: every frame, `lowest`: the clip as a whole), `ground`, `flat` (both soles level on the floor), `seat` (hips over the soles), `feet_of`, `upright` (the seated trunk's lean taken out), `rest` (hands lie on the thighs), `tall` (hips up), `straight` (legs as at attention), `hang` (arms down at the trouser seam, palm to the thigh), `right_arm` (that arm from another Mixamo clip), `touch` (a finger on brow or ear), `keys` (the right arm from a few key poses, `tools/arm_keys.py`, with `prop`: what the hand holds, and `seconds`: a length of its own). The game sizes a pilot by the height of the Head bone, so 2.7 m/s in the base is 3.66 m/s in the files, and 1.25 is 1.69.

To look and to measure:

| command | what |
|---|---|
| `./py tools/clip_sheet.py out.png clips=work/clips cases=walk,sit` | pictures in two seconds, without the game |
| `./py tools/clip_run.py dump OUT libs=DIR frames=30` | every bone in every case, played by the game's own code in a copy of its public source (`NDIV_STAGE` names the copy) |
| `./py tools/clipcheck.py OUT out=table.md` | hands and arms in the body, soles, joint volume, twists, foot slide; names every upper arm turned more than 60 degrees |
| `./py tools/clip_run.py film DIR libs=DIR` | films, the game's own pilot beside ours |

A trap: Godot's import drops the track of a bone that never leaves its rest pose, and the bone then stays where the clip before left it. `clip_library.py` turns such a bone by 0.2 degrees. Do not switch off `remove_immutable_tracks` instead: the clip then carries the library's bone lengths into every pilot.

What the engine does not allow (one clip set for her and him, the jog at two speeds, the arm at the lips, the dances) is in [animation-limits.md](animation-limits.md), every clip in [animation-list.md](animation-list.md).
