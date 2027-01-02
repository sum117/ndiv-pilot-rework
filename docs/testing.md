# Testing

The mod is judged in the game, beside the original. A build without errors says nothing about how it looks, and evenly lit pictures hide faults that the game's light shows.

## In seconds, without the game

| To see | Command |
|---|---|
| a finished model, with or without a jacket, in a clip | `./py tools/gamelook.py OUT.png "female_casual_bob.glb" "Walk_Loop@0.3,20" "Idle_Loop@1,90"` |
| the same with the mod's shaders and the game's light | `./py tools/celview.py OUT.png 'room;out/female_casual_bob.glb;25,4;0,.95,0,2.1'` |
| a pilot talking on the radio, from the finished zip | `./py tools/comms_look.py OUT.png 'hsd_bob;mood=1;at=0.5,1.2' 'mhs_messy;skin=3'` |
| wigs beside their drawings | `./py tools/hair_look.py OUT.png female_hair_braid` |
| body showing through a jacket | `./py tools/sleevecheck.py out/female_casual_bob.glb out/female_casual_jacket_bomber.glb` |
| clips as rows of pictures | `./py tools/clip_sheet.py OUT.png clips=work/clips cases=walk,sit` |

[tools/README.md](../tools/README.md) lists the rest.

## In the game

Put `out/pilot_rework.zip` into the `mods` folder of a copy of the game, so your own save stays out of it. In this order:

1. Clothing Studio: front, side and rear of each outfit, beside the original.
2. Studio animations: walk, run, sit, dance.
3. Wardrobe: every jacket from the front and from behind, every hat, every pair of glasses, on both outfits. The rescue jacket has the largest hood and is the hard case for long hair.
4. Base: beside an original pilot, seated, smoking, with a can.
5. A mission with SETTINGS > AESTHETICS > PILOT COMMS on CAMERA and on VN LARGE: a woman and a man talking, without a jacket.

Look at walking and jogging in motion. Hands go into hips and joints get thin there, and a standing picture shows neither.

### Test runs

The game starts a test run when it gets arguments after `--`. Test runs keep their own save.

```
NDIV.exe -- --lounge-test --test-pilot --mods=pilot_rework --zoom=2.2 --hold-test=<folder>
NDIV.exe -- --lounge-test --test-pilot --mods=pilot_rework --vend-test=<folder>
```
