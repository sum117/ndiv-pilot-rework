# Tools

`./build.py` in the main folder runs the build steps in the right order, so you rarely start one by hand. Run any other tool with `./py tools/<name>.py`. The first lines of each file say what it takes.

A pilot id is `<body>_<outfit>`, like `female_casual`. A wig id is `<body>_hair_<style>`, like `female_hair_braid`.

## Build steps

| Tool | What it does |
|---|---|
| `fbx2npz`, `mixamo2npz` | read the raw meshes and motions (Blender) |
| `build_body` | one shared head on every outfit, parts, texture places, joints and weights (Blender) |
| `paint`, `color`, `marks`, `face` | the texture of an outfit from its four drawings, in flat tones |
| `hair_compose`, `build_hair`, `paint_hair` | a wig from a mesh or from parts, painted and placed on the skull |
| `under` | the suit that is worn under a jacket |
| `jacket`, `jacket_drawing` | a jacket from its drawings and its JSON file |
| `redraw` | the clean surface of finished clothes |
| `fit_data`, `holds` | places for glasses, hats and hand props |
| `clip_fit`, `clip_library` | the animations, fitted to all bodies |
| `export_glb`, `pack_mod` | the finished models, and the zip |

## Look

| Tool | What you get |
|---|---|
| `celview` | finished models with the mod's shaders, in the game's light |
| `gamelook` | finished models, with a jacket or without, in any clip and moment. The fastest one |
| `hair_look` | wigs beside their drawings, from five sides |
| `jacket_grid` | the drawings of a jacket with a grid in metres |
| `clip_sheet` | clips as rows of pictures, without the game |
| `clip_run` | films and bone poses made by the game's own code |
| `onion` | drawing, raw mesh and finished body over each other |
| `poses`, `look`, `clay` | quick pictures while a body is being made |

## Measure

| Tool | What it finds |
|---|---|
| `clipcheck` | hands in the body, soles, foot slide, thin joints and twisted wrists, for every clip |
| `armcheck`, `solecheck` | the same for hands and soles alone, in seconds |
| `sleevecheck` | places where the pilot shows through a jacket |
| `hair_outline` | corners and flat places in the outline of a wig |
| `hair_fit` | proposes the numbers that place a new wig |
| `joints` | how much volume a bent elbow, knee or hip keeps |

## Settings

| Variable | What it is |
|---|---|
| `NDIV_GAME` | the folder with `NDIV.exe` in it. Default: `~/NeverDieInVain` |
| `NDIV_DRAW` | the command of your image model, only for `redraw` |
| `NDIV_STAGE` | a copy of the game's source, imported once with Godot, only for `clip_run` |
| `NDIV_SCREEN` | a command that gives a program a screen of its own, like `xvfb-run`, for `celview` and `clip_run` |
