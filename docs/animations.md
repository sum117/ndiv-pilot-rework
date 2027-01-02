# Animations

How the clips are fitted to both bodies. [animation-list.md](animation-list.md) has every clip the game plays, [animation-limits.md](animation-limits.md) what a mod can't change.

The game plays 25 clips on our pilots from five libraries (`assets/quaternius/…`: `UAL1_Standard`, `UAL2`, `UAL_Hand`, `UAL_Smoke`, `UAL_Drill`) and one dance file (`assets/anim/dance/sprint.json`) on every pilot, women, men and the named cast. There is one file per library for all of them, so a clip has to fit both bodies and every outfit. `config/clip_cases.json` lists each case the game plays, with who plays it. `config/clips.json` says for each clip where it comes from: a Mixamo clip (`mixamo`) or the game's own.

A clip sets the direction of each bone. A body with wide hips and narrow shoulders gets its hands pushed into the hips by a clip made for another body. That is why every clip is fitted, also the ones that stay the game's own.

`./build.py out/UAL1_Standard.glb` builds all of them in about two minutes:

1. `mixamo2npz.py` reads the FBX, `clip_pose.py` knows what the game does to a clip before it shows it (collarbones 60 % to the rest pose, head back 25 degrees, idle and seat with a calmer trunk and slower) and can undo it. So the pose that is wanted is the pose that is seen.
2. `clip_fit.py` puts the clip on the game's own skeleton and then, on all bodies at once (`work/fit/`, the finished models with every wrist only once: a few points more or less, and it finds another way round a hip):
   - keeps the upper arm at most 45 degrees behind the chest, softly from 26, with a quarter of a large swing in the collarbone;
   - turns the arms out of trunk, thighs, skirt, face and each other (`push`: smooth in time, the same turn for everybody);
   - gives half of a hand's twist above 25 degrees to the forearm, and most of a forearm's twist above 30 to the upper arm;
   - keeps an upper arm within about 55 degrees of turn round its own axis, or the shoulder pinches like a sweet wrapper: the elbow goes round the line from shoulder to wrist (`swivel`), and `push` treats 53 degrees, and 65 in the forearm, as a wall;
   - puts the soles on the floor, holds a planted foot still at the speed of the game (`ground`, m/s on a pilot 1.84 m tall), and lifts the other foot over the floor.
3. `clip_library.py` writes the libraries. Names stay. Clips that never play on our pilots stay as they were, also the four with the rifle (`Drill_Port`, `Drill_Present`, `Drill_Aim`, `Drill_Fire`): only the game's own soldier carries it.

What a clip may ask for in `config/clips.json`: `part` (seconds of the source), `yaw` (degrees, or `front`), `head_pitch`, `chest`, `own_length`, `blend`, `floor` (`stand`: every frame, `lowest`: the clip as a whole), `ground`, `soft` and `knees` (see below), `even` (small jerks taken out: trunk, arms and legs averaged over that many frames), `begin` (a loop starts at the frame that is nearest to this clip), `flat` (both soles level on the floor), `seat` (hips over the soles), `feet_of`, `upright` (the seated trunk's lean taken out), `rest` (hands lie on the thighs), `tall` (hips up), `straight` (legs as at attention), `hang` (arms down at the trouser seam, palm to the thigh), `right_arm` (that arm from another Mixamo clip), `touch` (a finger on brow or ear), `keys` (the right arm from a few key poses, `tools/arm_keys.py`, with `prop`: what the hand holds, and `seconds`: a length of its own). The game sizes a pilot by the height of the Head bone, so 2.7 m/s in the base is 3.66 m/s in the files, and 1.25 is 1.69.

The game blends every change of clip in a fixed 0.2 seconds and always starts the new clip at its first frame. So what a start or a stop looks like is decided by two things in the clips: the head of idle, walk, jog and sprint hangs about the same (`head_pitch` 5 to 8 degrees), and walk and jog begin at the frame nearest to the idle (`begin`).

Holding a planted foot still moves the legs away from the clip. Without care that shows as a jolt when the foot lands and leaves: `soft` rounds the correction over that many frames, and `knees` lets a leg come near its full length slowly (0.06: over its last 6 %) so that the knee doesn't snap straight. In the jog 0.6 frames of `soft` leave 0.7 cm of slide, 1.5 frames 2.6 cm.

To look and to measure:

| command | what |
|---|---|
| `./py tools/clip_sheet.py out.png clips=work/clips cases=walk,sit` | pictures in two seconds, without the game |
| `./py tools/clip_run.py dump OUT libs=DIR frames=30` | every bone in every case, played by the game's own code in a copy of its public source (`NDIV_STAGE` names the copy) |
| `./py tools/clipcheck.py OUT out=table.md` | hands and arms in the body, soles, joint volume, twists, foot slide; names every upper arm turned more than 60 degrees |
| `./py tools/clip_run.py film DIR libs=DIR` | films, the game's own pilot beside ours |

A trap: Godot's import drops the track of a bone that never leaves its rest pose, and the bone then stays where the clip before left it. `clip_library.py` turns such a bone by 0.2 degrees. Do not switch off `remove_immutable_tracks` instead: the clip then carries the library's bone lengths into every pilot.

The meme heads (Chad, Peepo, Apu, Wojak, Doomer) use the same clips on an old body of the game, `scripts/chibi_rig.gd`. It reads how hips, chest and head turn on the skeleton inside `UAL1_Standard.glb`, and takes off the stoop of the pack's clips by fixed angles, 18 degrees in the chest. Our clips have no stoop, so in v1 that body bent backwards. `clip_library.py` puts seven bones named `lean_…` into the skeleton of the file (`LEAN`). In each clip we changed, they give hips, chest and head the lean of the pack's own clip, and arms and legs stay where they are. Pilots have no bones of that name, so they don't see it. `run_m.glb` is the men's run of that body, made from our jog. To look at it, turn him sideways: from the front the bend does not show.

What the engine does not allow (one clip set for her and him, the jog at two speeds, the arm at the lips, the dances) is in [animation-limits.md](animation-limits.md), every clip in [animation-list.md](animation-list.md).
