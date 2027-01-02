# The radio's camera

Pilots who talk on the radio are shown as a drawn anime face. The game does this with SETTINGS > AESTHETICS > PILOT COMMS on CAMERA or VN LARGE. It renders the pilot's own model (`hsd_*`, `mhs_*`) on a small camera, 480 x 360, and moves head, eyes and mouth by mood and voice. Its own shader and drawings are made for the game's own heads, so the mod brings both.

## The head

`comms_face.py` makes a picture for the head of each hardsuit. `export_glb.py` cuts the face out of the body as the mesh `Head_face` and gives it that picture. The texels are moved and not changed, so the head looks the same everywhere else. The picture also holds:

- the drawings: `pilots/<body>/refs/comms/cels.png`, at half its size. First row: lids in seven states. Second row: the white of the eye. Third: five brows. Fourth: nine mouths, then the iris and its lights. An iris is drawn in amber and tinted to the pilot's colour.
- the seat behind the pilot, `pilots/comms/seat.png`.

Where the drawings sit on the face is in `pilots/<body>/comms.json`, in pixels of a flat front view: 1024 for 26 cm. `clean` are the boxes where the painted eyes, brows and mouth are covered with skin first.

The seat needs a surface. Four points folded into the skull become one sheet over the whole window in the shader.

## The look

- `shaders/pilot_comms_face.gdshader` picks a drawing for each state and never blends two. The hair throws a hard shadow on the forehead, read from the depth picture. Brows and eyes show through the hair a little. Under a style with `hides_an_eye` in its `hair_*.json` they don't.
- `shaders/comms.gdshaderinc` makes hair and suit flat on this camera: one light tone, one shade, no lamp of the game. The game tells a shader nothing about its camera, so `on_comms` knows it by place and lens. If the game moves that camera, the numbers there have to follow (`scripts/pilot_comms/feed.gd`).
- Hair in its own colour and suits keep a plain material. `pack_mod.py` gives those a second pass (`set4_*_comms`), which has no size on any other camera.
- Lines and the blue edge are drawn by the sheet over the window, from the depth picture. The face itself is not in that picture, because it is drawn after it. So an oval around the skull keeps the blue edge off the locks beside the cheeks, and the face draws the hair in front of it once more.
- Bare skin outside the face (ears, neck, hairline) is handed over in pure red, and the sheet gives it the pilot's skin colour. Only the face's material is told that colour.

## The mouth

The mouth follows `speech.x`, the jaw: closed below .07, half open below .38, open above. Angry or alarmed pilots shout above .94. A shader has no memory, so a mouth can't be held for a number of pictures. The limits were chosen with 45 voice lines of the game: with them a mouth jumps to another drawing and back about once in two seconds, and a limit in the middle of the range did so twice as often.

## Checking

`./py tools/comms_look.py OUT.png 'hsd_bob;mood=1;at=0.5,1.2;skin=3;eyes=#48c2bd;hair=#c89a5a' 'mhs_messy'` shows pilots from the finished zip on the game's own camera, and with `OUT.mp4` and `line=VOICE.wav` it films them. It takes the shaders from this folder, so a change in a shader shows without a new zip. `SCALE=2` is the large window.
