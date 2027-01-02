# Jackets

How a jacket is cut from its drawings, and what the settings in `jackets/<style>.json` do.

The cloth starts as the pilot's own body as a distance field, spans its hollows, and stands off by what the drawing shows (`fit` = share of the drawn looseness that is kept at front, side, back, over and under the arm). Cut at hem, cuffs, neck and front. Same skin weights as the body, so it bends with her.

- Colour comes from the drawing: front and back where they see the cloth, the side view between `side_view` [t1, t2] (0 front, 1 back). The middle of the chest is mapped 1:1.
- The armhole seam runs over the shoulder and then in the crease between arm and chest. A straight cut gives part of the chest side to the sleeve, and its stripes smear there.
- What the drawing hides behind the seam is folded back, or held (`"hidden": "hold"`) when a stripe crosses the seam.
- A pocket that front and side draw in different places: `erase` it in one of them.
- Collar: profile `[out, up]` for front and back; its colours lie between two drawn lines (`collar_drawn` in and out).
- `"on": {"male": {...}}` in a style file holds what differs on one body: its drawings have their own collar and seam.
- `seam_drawn` is where the drawings put the armhole (x in metres). `hem_fade` [from, to]: up to which height above the hem the colours still follow the drawn hem. `side_hem` and `hem_drawn` give the hem by hand where the mask is noisy.
- `cover` adds polygons to the mask where the cloth is as dark as the jeans or the suit under it (dark ribs).
- `copy` [polygon, out, up] replaces a detail that crosses a stripe by the cloth beside it. `erase` smears there.
- Order for a new body: draw all views, look at them with `SEX=male ./py tools/jacket_grid.py OUT.png <style>` (a grid in metres), set the values above, `./build.py out/male_casual_jacket_<style>.glb`, look at it, correct, then look at it in the game's wardrobe. Two or three rounds per jacket.
- `./py tools/gamelook.py OUT.png "male_casual_crewcut.glb+male_casual_jacket_<style>.glb" "rest@0,0" "rest@0,90" "rest@0,180"` shows a jacket on a body from the front, the side and behind.

## Suits under a jacket

With a jacket cut for `msf_` (women) or `msm_` (men) the game shows that model instead of the hardsuit, whatever the hardsuit looks like. So each hardsuit has a slim version, `under` in `pilots/<body>/<outfit>.json`, and all of them share the jackets that were cut on `undersuit`, the slim version of the black and orange one.

- `like` is the suit it comes from. `a_pose` and `arms_out` are those of `undersuit`, or the sleeves bend in another place than the arms.
- `under_jacket.slim` is the body the plates are drawn in to, `gap` metres below its surface. `above` is the height where that begins, below the hem of the jackets. `cuff` is where it ends on the arm.
- `neck` [foot, top]: the height of the collar. A wide collar is scaled to the width of the slim one, but never into the neck. With `collar` instead, the collar keeps its shape.
- `cloth` takes the plates off as a whole: above `above` the picture shows the cloth of the outfit `from`, with its folds. Where that outfit is brighter than `light`, for example on bare arms, it is the `plain` colour.
- The drawn in points take their bone weights from the slim body, so they move with the sleeve.

Putting a jacket on, the game makes the arms thin from the elbow to the hand, and the wrist at the cuff looked like a stick. `wrists` in `body.json` prevents that. `from` is where along the forearm it begins, in metres from the hand joint. `room` is the largest radius at each place, so that nothing comes through a cuff. Models that are only seen under a jacket are stored wider by what the game takes away. Casual clothes keep a second copy of the wrist with the trunk, where the game does not change it (`tools/tuck.py`).

To check it, draw each slim suit with each jacket, from all sides and in motion, with `tools/gamelook.py`, and look at shoulders, collar, cuffs and hem.
