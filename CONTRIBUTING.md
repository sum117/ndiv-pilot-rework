# Contributing

Bug reports, ideas and pull requests are all welcome. You don't need to build anything to report a problem.

## Report a problem

[Open an issue](https://github.com/sum117/ndiv-pilot-rework/issues/new/choose) with a screenshot, and say which outfit, hairstyle and jacket it was, and what the pilot was doing. Turn off your other mods first and check that it still happens.

## Build the mod

It runs on Linux. You need:

- [Never Die in Vain](https://github.com/NeverDieInVain/never-die-in-vain/releases) 0.8 with its modding kit (`mods/MODDING_KIT`)
- Blender 5.3, Godot 4.7.2 (as `blender` and `godot`), Python 3 and Ninja
- [uv](https://docs.astral.sh/uv/), which gets the Python libraries on the first run
- `gcc`, ImageMagick and ffmpeg, only for the tools that make pictures and films

```sh
git clone https://github.com/sum117/ndiv-pilot-rework
cd ndiv-pilot-rework
export NDIV_GAME=~/NeverDieInVain     # the folder with NDIV.exe in it
gh release download -p pilot_rework.zip -D source     # the finished animations
./build.py
```

The result is `out/pilot_rework.zip`. After that, only what you changed is built again.

**The animations.** Eleven of them come from Mixamo, and Adobe doesn't allow passing those files on, so they aren't here. Without them the build takes the finished animations from the last release. That's fine for work on bodies, clothes and hair. To change an animation, sign in at [mixamo.com](https://www.mixamo.com), download the motions as FBX without skin, and put them into `source/mixamo/` with these names:

| File | Motion | File | Motion |
|---|---|---|---|
| `idle.fbx` | Catwalk Idle | `button.fbx` | Button Pushing |
| `walk.fbx` | Standard Walk | `phone.fbx` | Talking On Phone (hers) |
| `run_medium.fbx` | Medium Run | `phone_m.fbx` | Talking On Phone (his) |
| `sprint.fbx` | Sprint | `bored.fbx` | Bored |
| `sit_a.fbx` | Sitting Idle | `talk_a.fbx` | Talking |
| `sit_talk_a.fbx` | Sitting Talking | | |

## Where things are

| Folder | What |
|---|---|
| `pilots/female`, `pilots/male` | one body each: raw meshes, drawings, and a JSON file for the body, the paint, the face and each hairstyle |
| `jackets` | one JSON file per jacket |
| `config` | what both bodies share, and which animation comes from where |
| `shaders` | the cel light, the drawn look on the comms camera, and the game's three shaders that use them |
| `source` | the game's animation libraries before the fit |
| `tools` | the build steps and the tools to look and to measure, [listed here](tools/README.md) |
| `mod` | `mod.json` and the README inside the zip |

[docs/how-it-works.md](docs/how-it-works.md) explains each step, and [docs/adding-parts.md](docs/adding-parts.md) how to add a hairstyle, an outfit or a jacket.

## Send a pull request

1. Keep it to one thing, like one hairstyle or one fault.
2. Build it and look at it in the game, on both bodies if it touches both. [docs/testing.md](docs/testing.md) lists what to look at.
3. Fill in the template, with a picture from before and one from after. Movement needs a short video too.
4. Don't commit `work/`, `out/` or anything from Mixamo.

The mod can't have scripts. The game refuses mods with code in them. If your idea needs a change in the game's code, it belongs in [the game's repository](https://github.com/NeverDieInVain/never-die-in-vain).

AI tools are fine, this mod is made with them. Agents start at [AGENTS.md](AGENTS.md). Just look at the result yourself before you send it.

What you send goes under the same licenses as the rest: code under GPL-3.0-or-later, everything else under CC BY-NC 4.0. Only send work that you're allowed to share that way.
