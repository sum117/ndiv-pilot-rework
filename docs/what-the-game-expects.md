# What the game expects

File names, sizes and places that the game's code relies on.

- Models are `assets/pilots/set4/<prefix><hair>.glb`. Prefixes: `master_` casual, `hsd_` hardsuit in the lobby (since 0.8 the purple "lore-accurate" one, here the Type-99), `msf_` mediumsuit (the black and orange one of the Clothing Studio, and the one under a jacket: with a jacket cut for `msf_` the game shows `msf_` instead of `hsd_`, so a switch that changes one has to change both), `flightf_` flight suit, `fu_` uniform. The bald bases are `apose_web_rigged` and `hardsuit_hd_rigged`.
- Under any hat the game loads `<prefix>cap.glb`, for every hairstyle.
- Female hair names: bob, braid, cap, medium, pigtails, pixie, ponytail, spacebuns, topbun, twintails.
- The rest pose is an A-pose. Jackets are fitted along the original's arm line, so the arm line has to match (`a_pose`).
- The mesh `crown` comes first in the file, so the hair roots go under the wig. The game keeps that layer by file name (`wardrobe_fit.gd`, `_roots`): two models with one name in one process share it, which is why `clip_stage.gd` clears it.
- In the base each pilot is scaled until the Head bone stands at one fixed height. Here that is 0.7385, or 1.354 skeleton units for a real metre. Props are placed in real centimetres, so `holds.py` has to use this scale. The Clothing Studio does not scale, and props look 30 % too large there.
- The finger poses for props are the clips `Grip_*` inside the GLB. The hand position is in `data/prop_holds.json`, and a mod changes it with `patches/<mod id>/data/prop_holds.json`.
- The radio window (SETTINGS > AESTHETICS > PILOT COMMS, CAMERA or VN LARGE) shows a pilot only if the model in `hsd_*` or `mhs_*` has a mesh whose name begins with `Head`. Without one the still portrait stays, and the log says nothing. Here it is `Head_face`. `scripts/pilot_comms/face.gd` takes the colour picture of that mesh's material, puts `shaders/pilot_comms_face.gdshader` over it and lays flat front coordinates on it (`UV2`). A mesh that begins with `hair` gets the pilot's hair colour. Everything else on the model keeps its material, so nothing tells it the pilot's skin colour.
- The game shows no camera for a pilot who wears a jacket.
- The game lays one iris mask per model over all its surfaces. Two meshes with different pictures need their irises at places where the other one uses no texel.
- A mod may hold assets, data and shaders, never scripts.
- The remade woman stands about 5 % shorter in the base than the original, because the game scales by the Head bone.
- The Clothing Studio of game version 0.8 puts a prop at the feet when a mod ships saved positions for the bald body it shows. That is why the mod ships none for five of the bodies (`studio_holds`). The game's source has the repair since 2026-12-30.
