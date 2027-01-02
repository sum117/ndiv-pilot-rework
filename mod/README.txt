PILOT REWORK for NEVER DIE IN VAIN
by sum117

What it changes
  - New bodies for the female and the male pilot: casual clothes, hardsuit and officer's uniform.
  - New models of Capt. Kurenai, Lt. Yashiro and Col. Kuze, made after their portraits.
  - New versions of the hairstyles, drawn in the same style as the bodies.
  - New versions of the wardrobe's jackets, cut to the new bodies. Hats and glasses fit the new heads.
  - New movement. The sprint and ten of the game's shared clips are new: idle, walk, jog, sitting, talking (standing and
    seated), the phone, the two rail clips and pushing a button. Six more have a new right arm: holding a drink, the two
    sips, the two smoking clips and the salute at the funeral. Nine are the game's own, fitted to these bodies: folded
    arms, picking up, darts, pool, climbing in, the grip on the cable, being lifted, the fall, and standing at attention.
    Dances and the rifle drill stay as they were.
  - Cel shading for these models. It replaces the game's shaders for skin and for hair. Every other model that uses them
    looks as before.
  - Drawn faces on the radio. Set SETTINGS > AESTHETICS > PILOT COMMS to CAMERA or VN LARGE. This replaces the game's
    shader for the face in that window. A pilot in a jacket has the still portrait there, as in the game itself.
  - The purple hardsuit that pilots wear since 0.8 is new: the Type-99 of the UN. Three more are switches, see below. Each
    has a slim version for under a jacket.
Hair, skin and eye colours still come from your pilot. The dog and the frog keep their own models, and their jackets fit.

Switches, under SETTINGS > MOD SETTINGS (all off at first, restart after a change)
  - HARDSUIT: BLACK AND ORANGE: the one of version 1 instead of the Type-99.
  - HARDSUIT: TYPE-77: the black and white Type-77.
  - HARDSUIT: BLACK ARMOR: plain black armor, for the man only.
  - YASHIRO'S HAIR: the women's style MEDIUM becomes Lt. Yashiro's long hair.
  - KURENAI'S HAIR: the women's style TOP BUN becomes Capt. Kurenai's bun with the long front locks.
  - KUZE'S HAIR: the men's style SLICKED BACK becomes Col. Kuze's hair.
  - HAIR: LONG WITH BRAID: the women's style BRAID becomes long hair with two side braids and a blue bow.
  - HAIR: LONG STRAIGHT: the women's style PONYTAIL becomes very long straight hair.
  - HAIR: OVER ONE EYE: the women's style PIGTAILS becomes long hair that covers one eye.
  - HAIR: MAN BUN: the men's style MEDIUM becomes swept back hair with a loose bun.
  - YASHIRO: BLUE EYES: blue eyes for Lt. Yashiro instead of the amber ones of the portrait.
A switch for hair changes that style for every pilot you see who wears it, and your hair colour still works. A switch for a
hardsuit changes it for every pilot you see. If more than one is on, the last one in the list counts.

How to install
  1. Put the zip into the "mods" folder next to NDIV.exe. Don't unpack it.
  2. In the game: MODS, tick PILOT REWORK, restart.
To remove it, untick it there and restart. Your save is not touched.
You can play with people who don't have it: they see their own pilots. The clips are shared by every pilot in your game,
so pilots of other mods that use the same clip library move the new way too. It holds models, pictures, clips and
shaders, and no scripts. Another mod that replaces the same shaders will not work together with this one.

Known limits of this version
  - At the award ceremony the saluting hand goes into the hair. The game's code places that hand, not a clip.
  - When Capt. Kurenai jogs, a boot shows through the back of her coat for a moment. The game has no collision for boots.
  - Feet slide a little when a pilot runs in the field: the game plays one jog at two speeds.
  - When a BETA grabs a pilot, the pilot's arms and legs don't follow the grip yet. That needs a change in the game's code.

How it was made
AI tools were used throughout. The drawings come from Gemini and the raw meshes from Tripo. A set of scripts, written
with Claude, builds the shared head, the skeleton weights, the cel textures, the jackets and the fit of hats, glasses
and props from those files.

Credits and licence
  - Never Die in Vain original material (c) 2026 Cigar-Frog Games. The skeleton, hand poses and fitting tables were
    adapted for these models. The game's original art and sum117's models, pictures and data are licensed under CC BY-NC 4.0:
    https://creativecommons.org/licenses/by-nc/4.0/
    Share and change them with credit. Never sell them.
  - The files in "shaders" are code of the game, changed on 2026-12-31 and 2027-01-02 by sum117 (a cel light and a drawn
    look for the radio were added; pilot_comms_face.gdshader is written new and uses the game's inputs). They are
    not under CC BY-NC but under the GNU General Public License, version 3 or later, without any warranty. The files are
    their own source. The licence is in LICENSE-CODE-GPL-3.0.txt.
Third-party material keeps its own terms:
  - Quaternius Universal Animation Library: CC0, https://creativecommons.org/publicdomain/zero/1.0/
  - Idle, walk, jog, sprint, sitting, talking, the phone, the rail and "interact" use Adobe Mixamo motion, adapted for this
    mod. The CC licence does not cover these motions.
  - Method for clothes and hair in code: anime-pilot by Andrew DiZenzo (MIT), https://github.com/andrewtdiz/anime-pilot
  - The licence does not cover the underlying Muv-Luv rights.
Never Die in Vain is an unofficial fan game, not affiliated with the Muv-Luv rights holders.
