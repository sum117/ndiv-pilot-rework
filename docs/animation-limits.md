# What the game plays, and the limits of its engine

From the game's public source, read on 2026-12-30. Line numbers belong to that copy.

## Clips nothing plays

They stay in the libraries, unchanged, because a later version of the game may ask for one.

- `UAL1_Standard.glb`: 33 of 43, among them `Sprint_Loop`, `Walk_Formal_Loop`, `Crouch_*`, `Pistol_*`, `Sword_*`, `Swim_*`, `Jump_*`, `Roll`, `Driving_Loop`, `Sitting_Enter`, `Sitting_Exit`, `Dance_Loop`.
- `UAL2.glb`: 126 of 134 (all swords, shields, zombies, farming, wall runs, side and backward walks, `ClimbUp_2m`, `Consume`).
- `UAL_Hand.glb`: `Drag_R_f` and `Drag_R_m` (the older drag; `Smoke_Drag` took over). Its `Grip_*` are hand poses; our models carry their own.
- `UAL_Smoke.glb`: `Pose_REST`, `Pose_RAISE`, `Pose_LIPS`, `Pose_LOWER` (the poses its two clips were made from).

## Clips that never play on our pilots

`Drill_Port`, `Drill_Present`, `Drill_Aim`, `Drill_Fire` in `UAL_Drill.glb`: the honour guard at the funeral. Only the game's own soldier stands there (`funeral_3d.gd:44,370-372`), and a new pose takes his left hand off the rifle. They stay the game's own.

## Her clips and his clips

Not possible as a mod without code. `set4_pilot.gd` keeps one library per pack (`WALK_LIB`, `LIB2`, `HAND_LIB`, `SMOKE_LIB`, `DRILL_LIB`, lines 12-16) and loads that same file for every pilot (`_source`, line 590). Only the sip has one clip for her and one for him (`hand/Sip_R_f`, `hand/Sip_R_m`). So a clip has to fit both bodies, every outfit, and the game's own models that share the file (Kurenai, Kuze, Yashiro). That is why the fit runs on all of them at once.

## Limits of the engine

| what is seen | why | line |
|---|---|---|
| One set of clips for women and men, and for the named cast | one file per pack for every pilot | `set4_pilot.gd:12-16`, `590` |
| The feet slide when a pilot runs in the field | the same jog is played for 2.7 m/s in the base and 3.6 m/s in the field; the clip is made for 2.7 | `kagari_walk.gd:58-69`, `set4_figure.gd:19,250` |
| At the top of a sip or a drag the arm is not the clip's | the code bends shoulder and elbow until the can or cigarette meets the lips, and turns the hand so that one fixed side of the rim meets them. That side has to lie towards the wrist, or the can tips over the face: `turn` and `tilt` of the props in `config/body_defaults.json` | `set4_reach.gd` |
| The award salute cannot be replaced, and its hand goes 6 to 8 cm into head and hair | the arm is set by code, there is no clip. The code puts the wrist, not the fingertips, 0.24 arm lengths over the Head bone and 0.2 ahead of it, and leaves the hand turned as in the idle. The change it needs: the target further out to the right by the length of the hand, and the hand turned so that its fingers point from there to the brow | `awards_salute.gd:41-75` |
| Nobody leans back to drink or smoke | clips of the packs `hand` and `smoke` move only the right arm; head and trunk stay with the clip under them | `set4_pilot.gd` (`pack_clip`) |
| The grab: arms and legs don't answer to the monster | the monster's feeding cycle and the way of the body run on one clock (`beta_feed.gd`), the pilot's limbs play the loop `LiftAir_Idle` on their own. It needs a clip made for that cycle, started with it, and hold points for pilots of 1.56 and 1.65 m instead of 1.75 m | `beta_feed.gd`, `set4_figure.gd:24,266` |
| The four dances are the game's own | they are missing from the public source, their files also drive the machines (radio wheel, cutscenes), and no dance on Mixamo has these names | `lobby_dance.gd:12`, `dance_clip.gd:11` |
| The collarbones move only 40 % of what a clip says, and never in the sprint and the dances | the code eases them to the rest pose; a dance file has no turn for them | `set4_pilot.gd:23,660`, `dance_clip.gd:12` |
| The fingers of a clip are never seen on our pilots | the code drops them and lays a hand pose over | `set4_pilot.gd:544-585` |
| Leaning on a rail happens where there is no rail | loitering picks those clips anywhere; that is why both are now clips that need no rail | `iso_life.gd` |

A trap in the game's import, now avoided: Godot drops the track of a bone that never leaves its rest pose (`animation/remove_immutable_tracks=true`). The bone then stays where the clip before left it. In the game's own `UAL2.glb` and `UAL_Drill.glb` that is the lower spine. Switching the setting off is worse: the clip then carries the library's bone lengths into every pilot. The new libraries turn such a bone by 0.2 degrees, which keeps its track.
