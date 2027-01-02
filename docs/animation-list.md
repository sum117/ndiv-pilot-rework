# Every clip the game plays on our pilots

The cases are in `config/clip_cases.json`, the sources in `config/clips.json`, and `tools/clipcheck.py` measured the numbers (31 December 2026; walk, jog and sprint on 1 January 2027).
Each case is played by the game's own code on all outfits. The numbers are the worst of all outfits and both bodies, in cm on a pilot 1.84 m tall; before → after. In the base she stands 1.36 m, so 1 cm here is 0.74 cm there.

What the code does to every clip (`set4_pilot.gd:657-678`): collarbones 60 % to the rest pose, head tipped back 25 degrees, hips moved to the pilot's own height; the clip's fingers are dropped, the hand poses `Grip_*` of `UAL_Hand.glb` are laid over. The drill is the exception.


## Idle life

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| idle | UAL1 Idle_Loop | standing about, base of every one-armed clip, on foot beside the machine | yes | trunk and legs 60 % to rest, hips 60 % back over the feet, 0.55 speed | Mixamo, Catwalk Idle | 0.0 → 0.0 | 2.9 → 3.1 | 2 → 2 | 4 → 4 | 1.01 → 1.01 | -0.5 → -0.2 |
| idle_talking | UAL1 Idle_Talking_Loop | talking on her feet; loitering, a word with the captain, waiting at pool, the classroom, the funeral's speaker | yes |  | Mixamo, Talking | 0.0 → 0.0 | 4.0 → 1.4 | 52 → 41 | 6 → 20 | 0.80 → 0.82 | -0.9 → -0.3 |
| phone | UAL2 Idle_TalkingPhone_Loop | loitering, on the phone | yes |  | Mixamo, Talking On Phone, her | 0.0 → 0.4 | 2.8 → 0.0 | 52 → 53 | 70 → 38 | 0.67 → 0.70 | -0.9 → -0.6 |
| rail | UAL2 Idle_Rail_Loop | loitering, waiting at pool (no rail is there) | yes |  | Mixamo, Bored | 0.0 → 0.0 | 6.1 → 1.3 | 2 → 33 | 39 → 11 | 0.80 → 1.01 | 1.9 → -0.6 |
| rail_call | UAL2 Idle_Rail_Call | loitering (no rail is there) | yes |  | Mixamo, Talking On Phone, his | 0.0 → 0.0 | 6.1 → 0.0 | 69 → 43 | 127 → 32 | 0.48 → 0.73 | 1.9 → -0.3 |
| fold_arms | UAL2 Idle_FoldArms_Loop | loitering, Lt. Yashiro in her classroom | yes |  | the game's clip, fitted | 2.4 → 0.7 | 7.0 → 3.0 | 28 → 30 | 26 → 31 | 0.80 → 0.72 | -1.1 → -0.9 |

## Movement

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| walk | UAL1 Walk_Loop | walking in the base and in the field | yes |  | Mixamo, Standard Walk | 0.0 → 0.0 | 2.1 → 3.1 | 26 → 25 | 25 → 3 | 0.96 → 1.01 | -0.8 → -0.7 |
| jog | UAL1 Jog_Fwd_Loop | running in the field, other players' older runs | yes |  | Mixamo, Medium Run | 0.0 → 0.0 | 0.0 → 0.6 | 28 → 29 | 8 → 6 | 0.75 → 0.83 | -1.0 → -0.5 |
| sprint | dance/sprint.json | Shift in the base | yes | the turns of 15 bones, collarbones and fingers left alone | Mixamo, Sprint | - → 0.0 | - → 2.2 | - → 36 | - → 38 | - → 0.76 | - → -2.5 |

## Sitting

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sit | UAL1 Sitting_Idle_Loop (the base: eased, slowed) | every chair, bed, bench and tub | yes | trunk 50 % to rest, 0.6 speed | Mixamo, Sitting Idle | 3.3 → 0.0 | 3.2 → 3.2 | 61 → 35 | 24 → 13 | 0.92 → 0.94 | 3.5 → -1.2 |
| sit_talking | UAL1 Sitting_Talking_Loop | spoken to while seated | yes | trunk 25 % to rest | Mixamo, Sitting Talking | 0.0 → 0.1 | 3.4 → 1.3 | 76 → 28 | 21 → 16 | 0.86 → 0.98 | 3.5 → -1.0 |
| sit_field | UAL1 Sitting_Idle_Loop (the field: as it is) | soldier camera, other players on the deck | yes |  | Mixamo, Sitting Idle | 8.2 → 0.5 | 3.1 → 3.2 | 61 → 35 | 24 → 14 | 0.92 → 0.94 | 3.5 → -1.4 |

## Games and machines

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| interact | UAL1 Interact | vending machine, lockers, door keypad, arcade (looped 25 to 45 s) | yes |  | Mixamo, Button Pushing | 7.0 → 0.0 | 4.6 → 1.0 | 62 → 34 | 74 → 8 | 0.76 → 0.88 | -0.9 → -0.4 |
| pickup | UAL1 PickUp_Table | taking the drink out of the machine | no |  | the game's clip, fitted | 8.5 → 2.0 | 2.8 → 0.3 | 2 → 3 | 48 → 34 | 0.82 → 0.84 | -0.8 → -0.3 |
| darts | UAL2 OverhandThrow | darts, one throw | no |  | the game's clip, fitted | 4.7 → 0.5 | 0.0 → 0.0 | 31 → 28 | 120 → 43 | 0.54 → 0.88 | -1.4 → -1.5 |
| pool | UAL2 Bow_Aim_Down | the shot at the pool table | yes |  | the game's clip, fitted | 0.3 → 0.0 | 0.0 → 0.0 | 35 → 30 | 126 → 69 | 0.60 → 0.69 | -0.9 → -0.3 |

## Smoking and drinking

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cig_rest | Smoke_Rest over Idle | a cigarette, standing | yes | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 0.0 → 0.0 | 3.9 → 2.7 | 60 → 2 | 20 → 21 | 0.93 → 0.86 | -0.5 → -0.3 |
| cig_drag | Smoke_Drag over Idle | a drag, standing | no | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 3.6 → 3.4 | 3.9 → 3.5 | 72 → 31 | 67 → 59 | 0.74 → 0.71 | -0.5 → -0.3 |
| cig_drag_sit | Smoke_Drag over Sitting_Idle | a drag, seated | no | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 2.7 → 3.8 | 3.9 → 3.0 | 66 → 38 | 40 → 83 | 0.70 → 0.70 | 3.5 → -1.1 |
| cigar_drag | Smoke_Drag over Idle, cigar | a cigar | no | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 2.8 → 3.0 | 3.9 → 3.0 | 72 → 31 | 64 → 61 | 0.73 → 0.71 | -0.5 → -0.3 |
| can_hold | Hold_R over Idle | a can, standing | yes | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 0.0 → 0.0 | 5.7 → 2.8 | 60 → 5 | 21 → 15 | 0.99 → 0.93 | -0.5 → -0.3 |
| can_sip | Sip_R_f / Sip_R_m over Idle | a sip, standing | no | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 0.0 → 0.0 | 5.6 → 2.7 | 60 → 23 | 36 → 63 | 0.85 → 0.74 | -0.5 → -0.3 |
| can_sip_sit | Sip_R over Sitting_Idle | a sip, seated | no | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 1.7 → 0.0 | 5.6 → 2.5 | 70 → 39 | 21 → 53 | 0.84 → 0.74 | 3.5 → -1.1 |
| mug_sip_sit | Sip_R over Sitting_Idle, mug | coffee, seated | no | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 1.7 → 0.0 | 5.6 → 2.5 | 82 → 47 | 21 → 55 | 0.84 → 0.74 | 3.5 → -1.1 |
| can_walk | Hold_R over Walk | walking with a drink | yes | right arm only, laid over the base clip; near the lips Set4Reach takes over | a new right arm from key poses | 0.0 → 0.0 | 5.8 → 2.9 | 60 → 25 | 24 → 25 | 0.96 → 0.93 | -0.8 → -0.5 |

## Sortie

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| climb | UAL2 ClimbUp_1m | into and out of the hatch, placed by the boarding's own clock | no |  | the game's clip, fitted | 3.7 → 0.0 | 2.6 → 1.8 | 43 → 33 | 63 → 37 | 0.76 → 0.82 | 2.7 → 2.6 |
| ride | UAL1 Idle_Torch_Loop | on the stirrup, one hand on the cable | yes |  | the game's clip, fitted | 5.9 → 0.0 | 1.4 → 0.0 | 29 → 27 | 64 → 39 | 0.81 → 0.91 | -0.9 → -0.4 |
| pole | UAL1 Idle_Torch_Loop (upper body) over Idle | a hand on the boarding pole | yes | upper body only, over the idle | the game's clip, fitted | 3.0 → 0.0 | 1.4 → 0.0 | 29 → 27 | 64 → 39 | 0.81 → 0.91 | -0.5 → -0.3 |
| squirm | UAL2 LiftAir_Idle_Loop | held in a BETA's grip, thrown from the machine | yes |  | the game's clip, fitted | 0.0 → 0.0 | 0.0 → 0.0 | 2 → 2 | 15 → 15 | 1.00 → 1.00 | 1.3 → 1.4 |
| dead | UAL1 Death01 | a pilot dies outside the machine | no |  | the game's clip, fitted | 6.9 → 0.4 | 1.3 → 1.5 | 84 → 51 | 123 → 44 | 0.58 → 0.80 | -7.5 → -7.7 |

## Drill and honours

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| attention | drill/Attention | the funeral, mourners and speaker | yes | played as it is, collarbones too | the game's clip, fitted | 8.6 → 0.3 | 8.6 → 1.7 | 131 → 7 | 21 → 9 | 1.00 → 1.02 | -3.1 → -0.2 |
| drill_salute | drill/Salute | the funeral, during the volleys | yes | played as it is, collarbones too | a new right arm from key poses | 8.6 → 0.0 | 6.4 → 1.7 | 131 → 51 | 20 → 4 | 0.99 → 0.76 | -3.1 → -0.2 |
| award_salute | AwardsSalute (code, no clip) over Idle | the award ceremony | yes |  | code, no clip | 0.0 → 0.0 | 2.9 → 2.7 | 2 → 2 | 27 → 28 | 0.84 → 0.84 | -0.4 → -0.2 |

## Dances

| case | clip | who and when | looped | what the code adds | now | hand, forearm in body | upper arm in chest | hand twist | forearm twist | elbow volume | lowest sole |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bubble_dance | dance/bubble_dance.json | G in the base | yes | the turns of 15 bones, collarbones and fingers left alone | **limit**: no source, see [animation-limits.md](animation-limits.md) | - | - | - | - | - | - |
| cherish_pop_dance | dance/cherish_pop_dance.json | G in the base | yes | the turns of 15 bones, collarbones and fingers left alone | **limit**: no source, see [animation-limits.md](animation-limits.md) | - | - | - | - | - | - |
| funnydancing_03 | dance/funnydancing_03.json | G in the base | yes | the turns of 15 bones, collarbones and fingers left alone | **limit**: no source, see [animation-limits.md](animation-limits.md) | - | - | - | - | - | - |
| bass_beats | dance/bass_beats.json | G in the base | yes | the turns of 15 bones, collarbones and fingers left alone | **limit**: no source, see [animation-limits.md](animation-limits.md) | - | - | - | - | - | - |

## Clips nothing plays

They stay in the libraries, unchanged, because a later version of the game may ask for one.

- `UAL1_Standard.glb`: 33 of 43, among them `Sprint_Loop`, `Walk_Formal_Loop`, `Crouch_*`, `Pistol_*`, `Sword_*`, `Swim_*`, `Jump_*`, `Roll`, `Driving_Loop`, `Sitting_Enter`, `Sitting_Exit`, `Dance_Loop`.
- `UAL2.glb`: 126 of 134 (all swords, shields, zombies, farming, wall runs, side and backward walks, `ClimbUp_2m`, `Consume`).
- `UAL_Hand.glb`: `Drag_R_f` and `Drag_R_m` (the older drag; `Smoke_Drag` took over). Its `Grip_*` are hand poses; our models carry their own.
- `UAL_Smoke.glb`: `Pose_REST`, `Pose_RAISE`, `Pose_LIPS`, `Pose_LOWER` (the poses its two clips were made from).

Clips that never play on our pilots, and what the engine does not allow: [animation-limits.md](animation-limits.md).
