---
name: animating-pilots
description: Changes how the pilots of Pilot Rework move - idle, walk, jog, sprint, sitting, talking, the phone, drinking, smoking, salutes and hand props. Use for a new or repaired animation, hands that go into the body, twisted wrists, sliding feet, props that sit wrong in the hand, and questions about what a mod can animate.
---

# Animating pilots

One file per library serves every pilot, women, men and the named cast. So each clip has to fit both bodies and every outfit.

## Before you start

1. Find the case in `docs/animation-list.md`. It says which clip the game plays, when, and what its code adds.
2. Check `docs/animation-limits.md`. The award salute, the lean of the trunk while drinking, separate clips for women and men, and the BETA grab can't be changed by a mod for game version 0.8.
3. Clips from Mixamo need its files in `source/mixamo/`. `CONTRIBUTING.md` has the names. Without them the build takes the finished clips from the last release, and a change in `config/clips.json` has no effect.

## The route

1. Change the entry in `config/clips.json`. `docs/animations.md` explains every setting.
2. `./build.py out/UAL1_Standard.glb` fits all clips.
3. `./py tools/clip_sheet.py out.png clips=work/clips cases=walk,sit` shows them in seconds.
4. `./py tools/clip_run.py film DIR libs=out` films them with the game's own code, the original beside ours. It needs `NDIV_STAGE`, see `tools/README.md`.
5. `./py tools/clip_run.py dump OUT libs=out`, then `./py tools/clipcheck.py OUT out=table.md` measures hands in the body, soles, twists and foot slide.

Judge a clip in motion. A still can look right while the arm snaps or the foot slides.

## Which source for which movement

- Whole body: a Mixamo clip, or the game's own clip fitted to the bodies.
- Only the right arm (a drink, a cigarette, a salute): `keys`, a few poses in numbers. The hand's place on the prop comes from `config/body_defaults.json`.
