# Hair

How a wig is made, placed on the skull and painted.

A wig comes from a Tripo mesh (`mesh`), or it is put together from `parts` by `hair_compose.py`: pieces of other wigs, locks along a path, braids, bands, a cap that follows the skull. Slickback, receding, messy, braid, pigtails, twintails and spacebuns are made this way.

- `hair_drawing.py` reads the tones from the wig's four drawings. Computed locks (`swept`), braids and cropped hair get their tones from their own shape. `hair_flows.py` paints strands along a flow given in numbers (ponytail).
- `./py tools/hair_fit.py <wig> EAR_Y EAR_Z [gap in mm]` proposes the numbers of `fit`. `hug` pulls the wig to the skull by height, `hang` moves tails clear of back and shoulders, `scalp` and `cut` remove what shows through or covers the face.
- `./py tools/hair_look.py out.png <wig> …` shows wigs beside their drawings from five sides. `CAP=1` shows what stays under a hat.
- `round` gives a wig its outline: the outer surface goes to a smooth distance from the skull (`LIFT` in `hair_shape.py`), and the locks keep the share `keep` of their relief above it. Hair that hangs loose has a `volume` in metres on top of that, tied hair almost none. The drawings decide how much: neither a box nor hair glued to the head. `leave` names buns and tails, `hangs` moves long hair with the hair above it, `temple` keeps the side locks off the eye.
- `./py tools/hair_outline.py out.png <wig> …` measures the outline from six sides: sharpest corner, longest straight piece, distance from the skull. The spikes of short styles and the place where a fringe leaves the forehead count as corners, so look at the picture too.
- `color` is the colour the game has for the style (`HAIR_HEX` in `set4_pilot.gd`); all flat tones come from it. The game leaves the texture alone at that colour and tints it at any other.
- `hair` in `body.json` lists the styles. `cap` names the wig worn under every hat: a wig of its own without buns, tails or volume, in #3b2a22, because the game compares the chosen colour with that one there.
