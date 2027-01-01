# Body shape

The places where a body needs care once it moves: shoulders, joints, armpits, and the trunk under a jacket.

## Shoulders of a uniform

`shoulder.pad` in `body.json` is the pad of a tailored coat: a stiff line `from` the collar `to` the edge of the shoulder, on which the boards lie flat, and `fall`, the line of the sleeve below it. `a_pose.shoulder_drop` is 0 for a uniform. Compare the outline with the drawing of lowered arms: collar, edge and sleeve have to agree within a centimetre.

## Joints that keep their width

Plain skinning mixes two bone poses in a straight line, which thins every bent joint: a knee in the run lost half its volume. `tools/joints.py` gives elbow, knee and hip two helper bones each, 12 in all. A helper sits on a real bone and never moves against it, so no clip and no code has to know it. Its bind matrix shears the joint along the limb, one helper forwards, the other back. At rest they cancel (the rest pose moves by less than 1e-12). When the joint bends, what is left of the two pushes the outer side out by `k sin(angle/2)`, which is what the mixing takes away.

- `joint_volume` in `body.json` holds `k`: elbow and knee .55, hip .3 by default. More than .65 gives a knee a lump.
- `helpers()` runs only at the export of a body or a jacket. Every other tool works with the 65 real bones. Cloth over a joint gets the same shear round the same point, so a sleeve stays outside the arm. The dog and the frog wear the male jackets and have no helper bones, so the import script of the jackets (`tools/jacket_binds.gd`) ties each helper's weights to the real bone under it. The shear is in the bind matrix and stays.
- `./py -W ignore tools/joints.py female_casual` prints the volume before and after.
- The shoulder is a ball and bends in every direction, so one pair of shears does not cover it. An arm raised above the shoulder still loses volume there.

The armpit is a matter of the mesh. A body made in a T-pose has its armpit triangles bunched up once the arm hangs, and they unfold in steps when it rises. `tools/armpit.py` lifts the arm by 40 degrees, irons the skin there and puts every point back, at most 8 mm away. It runs for an outfit with an `armpit` entry in `body.json` (only his casual outfit needs it; on hers it only made the arm thinner).
The light needs the same care: hard edges found while the skin is folded stay in the picture when it opens. `armpit_light` takes the normals there from the pose with the arm lifted. Both casual outfits have it.

Under a jacket the game tucks the body in, and `hideaway` in `rig.py` moves the armpit deep into the chest. If `tools/sleevecheck.py` finds body through the cloth, widen that zone (`keep_figure.hide`) first. Smoothing the cloth bends its stripes. The skin that turns with the arm is a piece of its own (`innerarm_*`, `turning` is the least arm weight): in one piece with the armpit it reached past the area that the game moves evenly, and a raised arm swung its edge out through the front of the jacket. Check with the talking, phone and rail clips, a walk does not show it.

## Why the trunk is stored low

The game narrows every body under a jacket: it moves each raw vertex stored between y 0.92 and 1.57. That cut a step into her hips. The trunk is its own mesh, stored 0.7 m lower with matching inverse binds, so the game draws it in the right place and never narrows it. Jackets are stored the same way.
