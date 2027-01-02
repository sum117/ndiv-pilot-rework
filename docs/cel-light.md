# The cel light

The mod's shading, and how it lives together with the game's own shaders.

`shaders/toon.gdshaderinc` is the light: two flat bands with one sharp border, a hard spot on lamps and buttons. `set4_skin` and `set4_hair_tint` are the game's own two shaders with that light added. On the radio's camera the same two draw in flat tones instead: [comms-camera.md](comms-camera.md). They use it only on textures that carry a mark (red of the material map = 128, set in `color.py`, `jacket.py`, `export_glb.py`). Everything else in the game keeps its light.

- Where two lights overlap, the second adds 40 % (`mix(sum, max, .6)`). Without that, ears and temples burn out.
- No single light adds more than .66 of the colour. The wardrobe's preview has a sun of 1.1 beside a strong ambient light, and pale skin came out white there. The lamps of the rooms stay below that limit.
- `edge` moves the border. Skin has it further round than cloth, so that a face stays mostly lit.
- `plain_face` in `export_glb.py` smooths the normals of the head to one egg shape. Without it the light models cheeks and sockets.
- `lit` in `jacket.py` does the same for the back of a jacket. The hollow between the shoulder blades drew a dark patch with a ragged edge there.
- The game puts its shaders on bodies in the rooms, but not in the Clothing Studio, and on hair only when it is tinted. So bodies and hair also carry Godot's own toon light as a material file. On a body, part of that light is fixed (`emission` .4, colour .55), because the studio adds up a sun, a second light and a strong ambient light. Jackets carry the shader itself, because the game never touches their material.
- `tools/celview.py OUT.png 'room;a.glb+b.glb;yaw,pitch;x,y,z,span' …` shows finished files with these shaders under the game's lights, `studio` for those of the Clothing Studio, `wardrobe` for the preview. `skin=#ffe1cc` is the palest of the game's four skin tones.
