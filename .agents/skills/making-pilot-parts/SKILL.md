---
name: making-pilot-parts
description: Makes, changes or repairs the look of the pilots in Pilot Rework - bodies, outfits, hairstyles, jackets, faces, textures and the cel light. Use for a new hairstyle, jacket or outfit, a torn or blurry texture, a wrong outline, clipping between body and clothes, thin joints, colors, and new drawings.
---

# Making pilot parts

A pilot id is `<body>_<outfit>`, like `female_casual`. A wig id is `<body>_hair_<style>`, like `female_hair_braid`.

## The route

1. Look at the part beside its drawing in `pilots/<body>/refs`. Name what differs before you change a number.
2. Find the cause. A fault in a picture can come from the shape, the texture, the weights or the light. `./py tools/onion.py` shows shape and drawing over each other.
3. Change the JSON file of that part. Change a tool only when no setting can say it, and then check a second part that uses the same tool.
4. Build only that part: `./build.py out/female_casual_braid.glb`. `./build.py -t targets` lists the names.
5. Check it with the skill `testing-the-mod`.

## What to read

| Part | Files | Page |
|---|---|---|
| New part of any kind | | `docs/adding-parts.md` |
| Hairstyle | `pilots/<body>/hair_<style>.json` | `docs/fitting-hair.md` first, then `docs/hair.md` for the settings |
| Jacket | `jackets/<style>.json` | `docs/jackets.md` |
| Kurenai, Kuze, Yashiro | `pilots/<body>/<character>.json` | `docs/characters.md` |
| Lines, folds and badges on clothes | `pilots/<body>/drawn/`, `redraw` in `paint.json` | `docs/redrawing-clothes.md` |
| Shoulders, elbows, knees, armpits, hips under a jacket | `pilots/<body>/body.json` | `docs/body-shape.md` |
| Colors and materials | `pilots/<body>/paint.json` | steps 3 and 4 in `docs/how-it-works.md` |
| Face | `pilots/<body>/face.json` | step 5 in `docs/how-it-works.md` |
| Shading | `shaders/` | `docs/cel-light.md` |

## Traps

- After a change of shape, the pictures in `drawn/` no longer fit. Draw them again.
- `body.json` of the woman is kept in a compact form. Edit it as text, don't write it back with a JSON library.
- A new hairstyle takes the name of one that the game already has. Another name never shows up.
- With a jacket on, the hardsuit pilot wears `undersuit`, a body of its own.
- Hair, skin and eyes are tinted by the game. Judge them in more than one color.
