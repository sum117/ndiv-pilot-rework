# Adding parts

What a new hairstyle, outfit, jacket or body needs.

- **Hairstyle**: the game's list is fixed (`HAIR_F` and `HAIR_M` in `set4_pilot.gd`), so a new wig takes the id of the style it replaces. A name outside that list never appears in the creator.
  1. Put the mesh in `pilots/<body>/mesh/hair_<style>.fbx`, or name `parts`, and the drawings in `refs/hair_<style>/`. Write `hair_<style>.json` with `round` and `color`, and check that `hair.styles` of `body.json` has the name.
  2. `./build.py work/mesh/<body>_hair_<style>.npz` reads the mesh.
  3. `./py tools/hair_fit.py <body>_hair_<style> EAR_Y EAR_Z` proposes `fit`. The two numbers are the top of the ear's cut-out in the wig's own mesh, in its own units.
  4. `./build.py`, then `hair_look.py` and `hair_outline.py`.
- **Outfit**: a dressed mesh and four drawings, one entry in `outfits` of `body.json`, its tones in `paint.json`, then `redraw.py pilot <id>`.
- **Jacket**: three drawings of each body wearing it in `refs/jacket_<style>/` (front, back, left_side), a new `jackets/<style>.json` with `like`, the name in `jackets` of `body.json`. Build it, then `redraw.py draw <body> <style>` draws the finished shape again from four sides into `drawn/jacket_<style>/`. The style must exist in the game's wardrobe under that name.
- **Body**: a new folder in `pilots/` with `body.json`, `paint.json`, `face.json`.
