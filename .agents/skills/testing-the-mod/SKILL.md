---
name: testing-the-mod
description: Checks a change in Pilot Rework before it is called done - fast pictures without the game, measurements, and what to look at in the game itself. Use after any change to a model, texture, shader or animation, before a pull request, and before a release.
---

# Testing the mod

Start with what takes seconds, end in the game. Commands and the full list are in `docs/testing.md`.

| You changed | Look at | Measure |
|---|---|---|
| Hair | `hair_clay` for the shape, `hair_look` with `CAP=1` for hats, then `celview` | `hair_outline`, `hair_clear` |
| Jacket | `gamelook` with the jacket, front, side and back, standing and in the walk | `sleevecheck` |
| Body or outfit | `gamelook` in the walk, the jog and sitting, also under a jacket | `joints`, `armcheck` |
| Animation | `clip_sheet`, then a film with `clip_run` | `clipcheck`, `solecheck` |
| Shader or color | `celview` in `room`, `studio` and `wardrobe`, with a pale and a dark skin | |

## In the game

- Use a copy of the game's folder, never somebody's save.
- Put the original beside the new pilot and use the same camera for before and after.
- Look at the hard cases: the rescue jacket with long hair, the uniform in a chair, a can at the lips, the jog from the side.
- The log must have no errors about the mod's files.

## Report

Say what you saw in the game, what you only saw in pictures, what you measured and what you didn't check. "It builds" is not a check.
