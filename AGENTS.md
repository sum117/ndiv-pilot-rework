# Pilot Rework

A mod for Never Die in Vain, a Godot 4.7 fan game: new bodies, hair, jackets, shading and movement for both pilots. Drawings, raw meshes and JSON files go in, `./build.py` makes the zip.

## Always

- **Change the source, never the result.** The numbers in `pilots/`, `jackets/` and `config/` decide everything, and the tools turn them into models. `work/` and `out/` are built again each time.
- **No code in the mod.** It holds models, textures, animations, data and two shaders. The game refuses anything else. If an idea needs a change in the game's code, say so and stop.
- **Keep the proportions.** The drawings in `pilots/<body>/refs` decide the shape of each body. A jacket, a clip or a repair must not make hips, arms or shoulders narrower.
- **Look at it before you call it done.** In the game's light, in motion, on both bodies if it touches both. Say how you checked: in the game, in pictures, by a measurement, or only by reading.
- **Mixamo files stay out of the repository**, also changed ones. So do files from the game's own packs.
- **English** for code, names, commits, issues and pull requests.
- **Publishing is the owner's decision.** No release, tag or merge without a yes. The same for anything that costs money, like credits for a mesh.

## Where things are

Open only what your task needs.

| You want to | Look at |
|---|---|
| Make or repair a body, an outfit, a hairstyle, a jacket or a texture | Skill `making-pilot-parts` |
| Change how a pilot moves, holds or salutes | Skill `animating-pilots` |
| Look at a change, measure it, or test it in the game | Skill `testing-the-mod` |
| Open an issue or a pull request | Skill `sending-changes` |
| Make a release | Skill `releasing` |
| Set up the build | `CONTRIBUTING.md` |
| Know what a step of the build does | `docs/how-it-works.md` |
| Know what a file must be called, or why a model lands in the wrong place | `docs/what-the-game-expects.md` |
| Know if a mod can change something at all | `docs/animation-limits.md` for movement, `docs/what-the-game-expects.md` for the rest |
| Find a tool | `tools/README.md` |
| Find open work | The issues and the board |

The skills are in `.agents/skills/`. If your tool doesn't load them, open the `SKILL.md` yourself.
