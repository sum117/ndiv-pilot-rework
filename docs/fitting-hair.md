# Fitting a hairstyle

How a raw mesh becomes a hairstyle that sits on the head like bob or medium. [hair.md](hair.md) explains each setting. This page gives the order of work, the numbers that worked, and what to change when a picture looks wrong. A wig that comes out of Tripo is about half finished: the other half is on this page.

## The rules

1. **Start from a mesh and its four drawings.** Bob, medium, pixie, topbun, spiky, sidepart and Yashiro are made this way, and so they look alike. Computed locks (`swept`, `hang` as free locks) are for what a mesh can't do: a braid, hair combed flat to the skull. Yashiro once had fifty computed locks. Each brought an outline and two dark edges, and the result looked ugly beside the other hairstyles.
2. **Place, outline, single locks, paint: in this order.** A later step never repairs an earlier one. Paint on a wig that sits wrong has to be made again.
3. **Clay before paint.** When something looks torn, look at the clay first (`hair_clay.py on`). If the clay is clean, the fault is in the drawings or in `drawing`, and no change of the shape will help. If the clay is torn, leave the paint alone.
4. **One change at a time, for a reason you can name.** Name the worst fault in the picture, find its row in the table below, change that number, look again.
5. **Neither a box nor glued on.** Some hairstyles need volume, and that must not make them square. The others lie closer, without looking as if they were stuck to the face.
6. **Go back to the approved concept, not to an idea of your own.** The mesh was made from a drawing that the owner approved. When the result is far from the portrait, lay that drawing beside it first: it already answers which lock hangs where. For Yashiro one round was lost with cutting her mesh to another shape, while the approved drawing already showed the right one.
7. **Never cut a lock out of a mesh.** The cut is an open edge that shows the inside, the layers under it end at other heights, and the paint tears along it. It shows at once in the game. Bend the lock instead (`bends`).
8. **Never mix lines of the drawings and strokes of your own on one wig.** Where they meet, a line gets a kink, splits or stops, and every one of these places shows. A wig with `ink` gets all of its paint from `ink`.
9. **Measure the outline against the approved drawing, from the front.** The width of the hair at the hairline and at the eyes, each divided by the width of the face. Yashiro's drawing has 1.26 and 1.44. Her hair had 1.53 and 1.67, and the head looked square and too wide. Nobody had measured.
10. **Pictures decide, numbers only warn.** `hair_outline` has passed wigs with a lock across the mouth.

## The tools

| Question | Command |
|---|---|
| Which outline is best, in seconds? | the same command with `CLAY=1 EYES=90,0` in front |
| Is the shape right, without paint? | `./py tools/hair_clay.py on out.png <wig> 0,0 40,0 90,0 180,0` |
| Which of these numbers looks best? | `./py tools/hair_try.py out.png <pilot> <wig> now 'pass' wider 'c["round"]["volume"] = .01'` |
| How does the finished model look, in seconds and without waiting for a turn? | `N=3 W=660 H=660 ./py tools/gamelook.py out.png <model>.glb "rest@0,-35,0,0,1.67,0,.42" …` (clip@phase, yaw, pitch, x, y, z, span) |
| Does long hair go into back, seat or jacket while she walks, runs and sits? | `./py tools/hair_swing.py <wig>` |
| How does it look in the game's light? | `tools/celview.py`, see the skill `testing-the-mod` |
| Does hair cut through face, ears or clothes, also with the head bent and turned? | `./py tools/hair_clear.py <pilot> <wig> out/<model>.glb bent.glb` |
| Does the wig cut through itself? | `./py tools/hair_cross.py <wig>`, compared with its own number before the change |
| Where on the wig is this spot, in millimetres? | `./py tools/hair_ink.py out.png <wig> u0,u1,v0,v1 [pixels per mm]` |
| Where are corners and flat places? | `./py tools/hair_outline.py out.png <wig> <a good wig>` |

`hair_try` is the fastest way to work: three or four variants in one picture, and the JSON file stays as it was. Painting and placing one wig takes under a minute. Build only the model you look at (`./build.py out/female_yashiro_yashiro.glb`). A full `./build.py` can take 15 minutes and more, so keep it for the end.

## Step 1: the mesh and its drawings

- `pilots/<body>/mesh/hair_<style>.fbx`, front towards -Y, and `refs/hair_<style>/{front,back,left_side,right_side}.png`, 1024 x 1024 on #dedede.
- Look at the raw mesh as clay from four sides (`hair_clay.py raw`). A hollow or a crumpled place in the raw mesh is repaired with `mend`, before the texture is laid out. `relax` comes after placing: it makes the surface flat, but the texture on it stays torn.

## Step 2: place it

`./py tools/hair_fit.py <wig> EAR_Y EAR_Z` proposes `fit`. The two numbers are the top of the ear's cut-out in the wig's own units, and everything hangs on them: measure them on a side view, don't guess. Check:

- The ear sits in its cut-out, seen from the side.
- The scale agrees with the crown, not with the length. A long wig that is scaled by its total height comes out too small for the head. `shorten` in `hang` changes the length afterwards.
- `stretch_z` lies between 1 and 1.25, because our skull is deeper than the ones in the drawings. It also pushes the cheek locks forward, often across the mouth. That is normal, and `pull` in step 4 takes them back.
- `clear` is .004. `over_ears` is true where hair runs over an ear.

## Step 3: the outline

`round` moves the outer surface to a smooth distance from the skull. Start with the row that fits:

| Hair | `volume` | `keep` | `hangs` | `temple` |
|---|---|---|---|---|
| Tied up: ponytail, buns, twintails | .001 | .5 | no | .018 |
| Braid, pigtails | .002 to .004 | .5 to .6 | pigtails | .010 to .018 |
| Loose and long: long_braid, long_straight, over_eye | .005 | .75 | yes | .010 |
| Loose: bob, medium, Yashiro | .006 to .007 | .6 to .75 | yes | .010 |
| Short and airy: pixie, messy, spiky | .007 to .008 | .7 to .9 | no | .022 for his |
| Cropped | .003 | .8 | no | none |

- Good distances from the skull are 16 to 29 mm above the forehead and 15 to 26 mm at the crown and the back. What made the old wigs look like boxes was 14 to 53 mm in front over only 3 to 9 mm at the crown. The jump makes the box, so lift the crown before you flatten the front.
- `keep` is the relief of the locks. Below .5 the hair looks like a helmet.
- Measure the width against the portrait before you choose `volume`: the hair at the height of the eyes, divided by the width of the face there. Measure the portrait, the concept and the clay in the same way. The crown grows with the sides, or the head looks like a mushroom.
- The sides make a head square, more than the crown. For long hair keep `lift.side` at .011 to .015 up to the height of the eyes and let it grow only above, to .023 at the crown.
- `lift.front` gives the distance in front by height (degrees above the middle of the head). `more` lifts one direction, for example the crown.
- `leave` names buns and tails, or they are pulled to the skull too.
- Locks that hang free get crumpled when each of their points moves by itself. `whole` [1.71, 1.65] (two heights) lets the hair below move in one piece with the hair above it. Yashiro's locks beside the neck looked "deformed and broken" until then.
- The lining behind the neck crumples in `clear`. `fit.neck` is the height below which `clear` leaves what lies deep in the neck alone (1.68 for Yashiro).
- `ridges` curves the edges of the locks while the mesh becomes finer. Without it they stay polygons, and close up that is easy to see. `fine` .0006 goes with it.

## Step 4: single locks

- `pull` moves what lies round a point, softly and on both sides alike. All numbers are metres on the placed head: `at` (x from the middle, y height, z to the front), `size` (how far it reaches in x, y, z), `move`. Read the place off the clay picture. It is the tool for a lock on the mouth, a tip beside the eye, a lock that sticks out at the ear, sides that are too narrow.
- Moves of 9 to 15 mm look natural. At 22 mm beside the cheek Yashiro's hair got a visible bulge. For more than that use a larger `size` or a second pull.
- `pull` turns nothing. A tip that points at the eye or the cheek needs `bends`: root, tip, and where the tip shall hang. Keep the length of the lock. Give each point its own half width (14 mm for a thin one, 30 for the whole end of a lock), or a bend takes the edge of its neighbour along and makes a step.
- Turn every point of a lock down the same way. When only the last corners move, the edge becomes a zigzag.
- `lay` puts a lock that stands off on the hair below it: `[[u0, u1, v0, v1], …]`, the area on the unrolled sheet of `hair_ink`. It measures the empty room under each point. Use it for a strand behind the ear that shows as a loop from the front. `pull` moves the strand and the hair under it alike, so the gap stays.
- A blue or dark spot in a lock is often a layer that lies under the wrong one. Find the corner in the raw mesh and move it with `points`, before the rounding. Pulling it afterwards makes it pierce.
- Both sides stay alike unless the owner asks for something else, even if the portrait is not.
- `hang` in `fit` moves a whole part clear of back, chest and shoulders between two heights. `hangs` in `round` moves long hair together with the hair above it.
- Long hair needs `falls`, two heights between which it goes over from the head to the back. Without it the back hair swings out like a board when she looks down. Let it start at the jaw and end at the shoulders ([1.63, 1.5] for Yashiro). With a lower end the tips turn with the head and go through the shoulder.
- A torn edge or chips on the ear: `tuck` them under it. Pulling them up or back folds them into a knot.
- A toothed hairline: `relax` two or three places along it, radius .02 to .035, 9 to 20 rounds. If the mesh has a closed cap in the opening for the face, do it in `open`, after the cut. Smoothing before the cut pulls the edge to the cap.
- A wig that is too short after scaling: `shorten` above 1 in `hang`. With `"ahead": 0` only the locks in front grow.

### Long hair

- Turn on `drape`, `falls` and, for hair to the seat, `"down_to": "pelvis"`. Hair that stays with the head swings through the back like a board.
- Locks that the drawing shows on the chest usually hang behind the shoulder in the raw mesh. `drape.over` brings them to the front, each along a curve of its own. Moving them together with one curve throws the cheek locks forward.
- Check with `hair_swing`: every outfit, alone and under each jacket, in seven poses. The long styles have 0.2 to 0.8 % on average and at most 2.7 %, in the fur collar of the sherpa, and nothing of it shows in the pictures. Hair that ends in a collar (man_bun) has up to 45 % and looks right.
- Run `hair_cross` after every change. More crossings than before means that a lock went through another one.
- Run `hair_clear`. Aim: nothing in face, ears and clothes, at rest, bent and turned to both sides. Single points in front of the eyes are thin tips: look at them.

## Step 5: the drawings, once more

The drawings that made the mesh never fit it exactly, and less so after steps 2 to 4. `paint_hair` prints an overlap for each view before and after its warp. Below about .9 before the warp, strokes land on the neighbouring lock and the paint looks torn. Yashiro's side had .778. Then draw the wig again over its own shape:

1. `./py tools/hair_clay.py raw DIR <wig>` makes four clay pictures.
2. Give the image model the **front** clay first, with the front drawing of medium as the example of the style. Ask it to keep the outline "pixel for pixel" and to add, move or remove no lock. Ask for neutral grey, one flat base, one flat shade, thin dark lines, one broken band of small pale glints.
3. Draw the **other views with your own finished front drawing as the example**. With medium as the example, the side and the back took over medium's outline.
4. `./py tools/hair_clay.py fits DIR <wig> front=… left_side=… back=…` Above .99 is very good. Below .98 draw it again.
5. Want other strokes? Edit the finished drawing ("remove this line, draw three long tapering lines from the parting"), with the portrait as a second picture for the flow. Check the overlap again.
6. `MIRROR=1 ./py tools/hair_clay.py take <wig> front=… left_side=… back=…` puts them in `refs/` and brings their greys to the levels of medium. Without `MIRROR` give `right_side` too.

The greys carry the texture. Brightness below 31 (of 100) becomes a line, up to 52 shade, up to 66.5 the base tone, above that the highlight. Medium has its base at 60, its shade at 44, lines below 30 and highlights at about 72.

Never mend a drawing with `combed` strands: those have another handwriting.

## Step 6: paint it by strokes instead

The four drawings look from the front, the sides and the back. A lock between temple and ear faces none of them. There a line breaks off, smears or jumps over an edge, and a shade gets a ragged border. A better drawing doesn't help, and no setting of `drawing` either. Short hair and hair that is tied up rarely has this problem. Long hair with free locks beside the face does. Paint such a wig with `ink`, all of it:

1. `./py tools/hair_ink.py out.png <wig>` unrolls the hair to one flat sheet, like the label of a bottle: paint above, clay below, with a grid in millimetres. u runs from the middle of the face (0) over her left ear (212) to the back (424), v is the height and goes on over the head above 1700. Zoom in with a box and a scale before you read a point.
2. Write down the edges and tips of the locks from the clay. Take the flow of the lines from the approved concept.
3. First the shade: along the lower edge of a lock, at the tips, in the hollow above the ear. Width 0 is a filled area, a number (5 to 13) a long leaf.
4. Then the glints: for each broad lock one band, 3 to 4 mm thick, with pointed teeth up and down (width `null`). The teeth lean with the hair, stand 4 to 6 mm apart, and long ones (15 to 20) alternate with short ones (4 to 8). Wide patches look like stars, teeth that don't touch like fingers, teeth of one length like a fishbone.
5. Then the lines, 1.1 to 2.3 wide. One long line from root to tip is better than three short ones. Two on a cheek lock are enough. Lead none over the step between two locks.
6. Give her left half only. The right half is its mirror. A wig with different sides (a braid, a fringe over one eye) takes the other form of `ink`, see [hair.md](hair.md): both halves, and `steps` finds the edges between the locks by itself.
7. Look at it from 0, 35, 90 and 180 degrees at full size, and close up at the ear. After each change of the shape the edges have moved: read them again.

The inner side and hair that lies under other hair become shade by themselves.

What went wrong before, so that it doesn't again:

- **Lines looked crooked although they were smooth on the sheet.** The surface has bumps, and a smooth line on a bumpy surface wobbles on the screen, by up to 6 mm. `plumb` shifts every line now. Don't smooth the mesh instead: that chewed the edges of the locks, twice.
- **Blotches on the locks beside the neck** were strokes of the outer hair that landed on hair further in. Strokes now only land on the outermost hair.
- **Draw a braid from its shape, never by eye.** The first strokes on the braid of `long_braid` crossed its strands, and in the game's light it was a lump. Make a map of the valleys (the closing of the distances from `hair_ink.outer` minus the distances), read the corners of each strand there, and put the folds (2.6 mm) on them, a shade where a strand goes under, one thin line along its middle and a glint beside it.
- **The last look is in the game's light** (`celview.py`, room), close up, from both sides and at the tips. `gamelook.py` hides teeth of light on thin locks, and smudges on the inner side.
- **Dark ticks across a hanging lock** come from `steps` where a thin lock crosses other hair. `free` and `drape.over` give such locks their own line.
- **A dark oval with a round end** is a wide shade stroke that starts in the open. Start it where the hair goes under something, or leave it out.
- **Nobody had looked from above.** The game's camera often looks down. Once every long wig had a dark blot on the crown and skin showed above a bun, and no view at eye height shows either. Look at `"rest@0,0,85,…"` and at `"rest@0,150,45,…"` too.
- **The picture didn't change after a new paint?** Look for "glb" in the output of `build.py`. Until January 2027 a change of the paint alone didn't rebuild the model.

## Step 7: the colour and the tones

- `color` must be the game's colour for the style. Only then does the game leave the texture alone. `shades` can name single tones.
- The light changes the colour. The room in the game multiplies it by about (1.18, 1.06, .85), so a blonde that is right as a number comes out orange. Measure the middle tone of the portrait and of the picture under `room`, correct `color` by the difference, then look at `studio` too: what fits the room exactly is grey there. Take a value between the two. Yashiro went from #d6a868 to #b69872.
- Few broad flat tones: one base, one shade, few lines, one broken band of highlights. Compare at the same size beside bob and medium. If the new wig has more lines than they have, take lines away. A portrait has hundreds of strands. Take over its shape and its flow, not its number of strands.
- `drawing` cleans what the projection leaves behind: `calm` lets one lock read one drawing and so removes blotches, `specks` removes small spots, `even` smooths the inner side, `tell` says which tones count as a speck.
- `scalp` is the dark skin under the hair. Too high, and it shows as a straight dark band between forehead and fringe.

## What you see, and what to change

| In the picture | Cause | Change |
|---|---|---|
| A corner above the forehead, flat crown | front far out, crown low | `volume` or `more` up, `lift.front` down |
| Hair glued to the head | `volume` or `keep` too low | `volume` +.002, `keep` +.1 |
| A gap between forehead and fringe | fringe too far out, or the hairline too high | `move` z, then `lift.front` at 10 to 45 degrees |
| A straight dark band along the forehead | the painted scalp shows | `scalp` down in steps of .005 |
| The fringe goes into the head | no root behind it | `clear` +.001, and a darker inner side under the arch of the fringe in the front drawing |
| A hard corner where the crown turns into the fringe, in profile | the distance in front changes too fast | `lift.front` in small steps, with the most at 40 to 55 degrees (a raised root) and less below 30. Lower `keep`. Look at it with `CLAY=1` |
| Single dark ticks at the notches between lock tips | the outlines of two tips meet there in the drawing | paint the notch and its short shade streak plain in the drawing |
| A lock across cheek or mouth | `stretch_z` pushed it forward | `pull` it back (z -.05) and a little out |
| A tip in the eye | | `pull` out by .009, or `temple` +.004 |
| Pointed "elf ears" from the front or the back | the lock over the ear stands further out than the hair round it | `pull` it in (x -.014), and give the sides more width |
| Sides narrower than in the portrait | | `lift.side` and `lift.front` at 70 to 90 degrees, then two `pull`s outwards, one before and one behind the ear |
| A thin loop beside the ear, from the front or the back | the strand stands off the hair below it | `lay` |
| Hanging locks look dented, folded or broken | `round` moved their points one by one | `round.whole`. Compare the clay before and after each step |
| Dark patches behind the neck | the lining is crumpled | `fit.neck`, and `ink`, which also gives the lining an even light |
| Tips like hooks on cheek or eye | the raw mesh curls them forward | `bends` |
| A line stops in the middle of a lock, or smears at the ear | the lock faces none of the drawings | `ink`, step 6 |
| A glint or a shade that ends at a straight edge | it goes on in another drawing | `ink`, step 6 |
| Pale patches inside the hair, behind the neck | the inner side takes tones from a drawing | `ink` makes the inner side shade |
| The head looks square or wide from the front | sides further out than in the drawing | measure rule 9, then `lift.side` down |
| Chips of hair on the ear, or a hole behind it | torn ends of the raw mesh | `tuck` |
| Teeth along the hairline | small folds in the raw mesh | `relax`, or the spots in `open` |
| Dark ticks across a lock beside the neck | it crosses other hair on the sheet | `ink.free` |
| Skin shows above a bun from behind | the hair ends above the knot | a small `pull` downwards, with a small z size so that the bun stays |
| Shade with a ragged edge | the edge follows texels and triangles | `drawing.rounded` .005 |
| Blonde looks orange | the warm light of the room | `color` with less yellow, see step 7 |
| Torn strokes, clay is clean | the drawing doesn't fit the shape | step 5 |
| Torn strokes, clay has a hollow | the raw mesh | `mend` |
| Dotted lines | mixed tones at the edge of a line count as base | `tell` [52, 66.5] |
| A block of shade with a straight edge | no drawing sees that place | `even` 2, or `drawing.without` for a misleading view |
| Blotches | | `calm` up to .14, `specks` up to 250 |
| Skin shows between two locks | | `scalp` up |
| Dark splinters on the outer side | the inner side pokes through | `keep` down, or `cut` for that place |
| Hair in the jacket | | `hang` with `back` or `out`, or `shorten` |

## An example: Yashiro

`pilots/female/hair_yashiro.json` uses nearly everything on this page. In the order it was made:

1. Placed with `hair_fit`. The cheek locks lay across mouth and nose.
2. `round` like medium, with `keep` .65 and a raised root in `lift.front`. Distances in profile: 46 mm above the forehead over 7 to 9 at the back became 35 and 20 to 26. A corner above the forehead stayed, and only a side view at full size showed it.
3. `pull` took the cheek locks back and the tips off the eyes. `hang` with `back` .035 took the long hair out of the jacket.
4. The paint was torn. The clay was clean, so the drawings were made again over the own shape: overlap .983 to .994.
5. One spot above the ear stayed torn. There the raw mesh had a hollow: `mend`.
6. `scalp` from .07 to .056 removed a straight dark band at the forehead. `even`, `calm` and `tell` removed a block of shade, blotches and dotted lines.
7. The sheets showed pointed ears, and sides narrower than in the portrait: three more `pull`s, chosen from four variants with `hair_try`.
8. Laid beside the portrait, width and colour were off. `lift` gave the width, `color` and `shades` came from a measurement.
9. A try to copy the one-sided locks of the portrait by cutting the mesh failed: open edges, 134 crossings at one temple, chipped paint. So back to the approved concept: the whole mesh came back, `bends` let the three points of the cheek lock hang down, `points` freed the tip of the ear lock and put a layer under the ear in its place.
10. Lines stopped at the cheek lock, an ear lock was smeared and a glint on the fringe was cut. All three lay between two drawings. Strokes over the drawings in six views cured these places and made new faults at every border: crooked and split lines.
11. So the whole wig got its paint from strokes on the unrolled sheet. At the same time `whole`, `neck` and `ridges` repaired the deformed locks beside the neck, and `lay` put the strands at the ears down.

## Before it counts as done

- `celview` from the front, 35 degrees, both sides, back and above, at full size, beside bob or medium and beside the portrait. Write down what is still different.
- The same with the head bent 20 degrees forward and turned 40 degrees to both sides (`hair_clear` writes that model with the clips `bend`, `turn_left` and `turn_right`).
- Every style that takes this wig with `of`, in its own colour, and a hat (`CAP=1` in `hair_look`).
- `hair_clear` and `hair_outline`.
- If you changed a tool: the meshes and textures of all other wigs before and after.
