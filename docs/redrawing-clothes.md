# Redrawing clothes

How finished clothes get their clean surface.

A drawing laid on a mesh is sharp only where both have the same shape. So the shape is finished first, and then the clothes are drawn again on exactly that shape:

1. `redraw.py` renders the finished jacket or outfit flat, without light, from the front, the back and both sides.
2. An image model (Nano Banana 3 here) redraws only the surface: "same outline, pixel for pixel", what is broken now, what must be there. The second picture is the design drawing, for style and colour. `words`, `broken` and `extra` come from `jackets/<style>.json` and from `redraw` in `paint.json`.
3. The picture is aligned with the render and measured. Good ones match by .97 to .998. The best of three tries counts, below .92 none does.
4. The pictures are laid back on the texture. The sides are drawn after front and back, over a render that already has those, so lines meet. Pixels at outlines, at skin and at a neighbour's colour do not count. What no picture sees takes the colour beside it at the same height, and front and back meet at the side seam.

`NDIV_DRAW` names the command that asks your image model. It is called with `--ratio 4:3 --prompt TEXT --refs PICTURE PICTURE --out PICTURE`, and has to write the new picture to `--out`.

```
./py -W ignore tools/redraw.py draw female bomber            # all four views of a jacket
./py -W ignore tools/redraw.py draw male bomber:front        # one view again
./py -W ignore tools/redraw.py look female bomber            # sheet in work/redraw/jackets/
./py -W ignore tools/redraw.py pilot female_uniform          # the same for an outfit, sheet in work/redraw/bodies/
```

The pictures are in `pilots/<body>/drawn/` and belong to the sources. **After a change of shape or of texture places, draw them again**: they fit one shape only.

Two settings for hard places: `front_first` in `redraw` gives pins and lapels to the front picture alone (half width in metres), and `plain_flank` in a jacket without stripes keeps a pocket from running on across the unseen side. A `pow()` in the light code needs a base that cannot fall below 0, not even by a rounding error, and a face needs a normal: one broken pixel turns into a black patch when the glow of a room spreads it. `export_glb.py` drops faces without area for that reason.

The shell of a jacket needs `rough` above .5. Below that the cel light puts one hard white spot on every fold, which is meant for zips, buttons and lamps; the shine of leather or nylon belongs in the drawing.

`shirt` paints the band of a collar behind a tie knot, where every drawing shows the neck.

A drawn badge breaks on a modelled one. Tripo models pins, ribbon bars and lapel notches as small lumps, and a line that runs over their walls smears or splits. `iron` in `body.json` lists such places, and `tools/iron.py` lays the surface flat there before the drawing goes on. `front_boxes` in `redraw` gives a bar that reaches past `front_first` to the front picture as well.

A white collar beside a dark coat shows every texel of a bad join. `clean_shirt()` takes thin lines off the white with a median, leaves the outline of the coat alone, and `shirt_edge()` draws the edge between the two again from a smoothed mask, with one even line. `knot` and `top` in the `shirt` settings are the height of the tie knot; everything above `top` is plain cloth. Look at such places with the hard-edge normals of the export (`corner_normals`), because smooth normals turn the tips of a collar grey in a test picture.

The model tidies what looks unusual to it. It moved the sleeve seam on his varsity's back, and there the old texture was put back over the sleeve tops (`match` .92 was the warning).
