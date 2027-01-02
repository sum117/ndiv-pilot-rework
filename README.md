# Pilot Rework

New pilots for [Never Die in Vain](https://github.com/NeverDieInVain/never-die-in-vain), the free Muv-Luv fan game. Both of them are remade, with everything they wear, so they look closer to the portraits you see on the comms.

![Before and after, in the casual clothes, the hardsuit and the uniform](docs/media/before_after.jpg)

**[Download v1.1](https://github.com/sum117/ndiv-pilot-rework/releases/latest/download/pilot_rework.zip)** (99 MB, for version 0.8 of the game)

## What's in it

- New bodies for the female and the male pilot, in casual clothes, hardsuit and officer's uniform
- Capt. Kurenai, Lt. Yashiro and Col. Kuze, made after their portraits. Kurenai's coat swings when she walks
- 16 hairstyles, 9 for her and 7 for him. Switches under SETTINGS > MOD SETTINGS give your pilot the hair of Yashiro, Kurenai or Kuze, or one of four more: long with side braids, long and straight, over one eye, man bun
- The purple Type-99 hardsuit. Switches change it into the black and white Type-77, the black and orange one or, for him, plain black armor
- 7 jackets for each of them, cut to the new bodies. The game's hats and glasses fit too
- Cel shading
- Drawn faces that talk on the radio, with SETTINGS > AESTHETICS > PILOT COMMS on CAMERA or VN LARGE
- New movement: idle, walk, jog, sprint, sitting, talking, the phone, and the arm that drinks, smokes and salutes
- Lighter models. Her hardsuit with hair went from 38k triangles to 21k

Hair, skin and eye colors still come from your pilot. The mod has no scripts, only models, textures, animations and shaders.

![The walk, in hardsuit and uniform](docs/media/walk.gif)

![All 16 hairstyles](docs/media/hair.jpg)

![The 7 jackets on both pilots](docs/media/jackets.jpg)

## Install

1. Download `pilot_rework.zip`. Don't unpack it.
2. Put it in the `mods` folder, next to `NDIV.exe`.
3. Open the game, go to MODS and tick PILOT REWORK.
4. Restart the game.

To remove it, untick it in the same place and restart. It doesn't touch your save.

Every release is scanned with VirusTotal. The link to the report and the checksum are in its [notes](https://github.com/sum117/ndiv-pilot-rework/releases/latest).

## Known problems

- When Capt. Kurenai jogs, a boot shows through the back of her coat for a moment.
- In the award ceremony the saluting hand goes into the hair.
- Feet slide a little when a pilot runs in the field.
- When a BETA grabs a pilot, the arms and legs don't follow the grip.
- It hasn't been tested in multiplayer.
- Another mod that replaces the game's skin, hair or comms face shader won't work together with this one.

The full list is in the [issues](https://github.com/sum117/ndiv-pilot-rework/issues), and the plan is on the [board](https://github.com/users/sum117/projects/5). Found something else? [Open an issue](https://github.com/sum117/ndiv-pilot-rework/issues/new/choose) with a screenshot.

## Change it or build it yourself

Everything the mod is made from is here: the drawings, the raw meshes, the settings and the tools that turn them into the zip. You can fix a hairstyle by changing numbers in a JSON file and running `./build.py`.

- [CONTRIBUTING.md](CONTRIBUTING.md): what you need, how to build, how to send a change
- [docs/how-it-works.md](docs/how-it-works.md): each step from drawing to zip, with a page for [hair](docs/hair.md), [jackets](docs/jackets.md), [animations](docs/animations.md) and the rest
- [docs/adding-parts.md](docs/adding-parts.md): how to add a hairstyle, a jacket or an outfit
- [AGENTS.md](AGENTS.md): the guide for AI agents
- [CHANGELOG.md](CHANGELOG.md)

## Made with AI

The drawings come from Gemini and the raw meshes from Tripo. The build tools, the textures, the rig and the animation work were made with Claude. Part of the movement comes from Mixamo.

## Credits and license

- Never Die in Vain and its original art are by Cigar-Frog Games. The skeleton, the hand poses and the fitting tables were adapted from the game.
- Animation libraries by [Quaternius](https://quaternius.com) (CC0). Eleven motions from Adobe Mixamo.
- The method for clothes and hair in code comes from [anime-pilot](https://github.com/andrewtdiz/anime-pilot) by Andrew DiZenzo.

The models, drawings, textures and data are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), and the code and shaders are under the GPL, version 3 or later. Those are the licenses of the game itself. You can change and share all of it with credit, and never sell it. Details in [LICENSE.md](LICENSE.md).

This is an unofficial fan project. Muv-Luv belongs to its rights holders.
