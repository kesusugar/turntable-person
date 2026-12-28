# LESSONS: what failed, why, and the cure

日本語：失敗の一覧。**顔に触る前に読む。** いちばん多くの時間を失ったのは「目・鼻・口を手で描いたこと」（4 回とも却下）。

## The five big ones

| symptom | cause | cure |
|---|---|---|
| Face reads as drawn, a doll, "not her at all" (refused four times) | lids, crease, brows, nostrils, lips **painted by script** onto evened skin | move the mesh onto the photograph's lines (within 1 px of 720) and lay the photograph on **unaltered** |
| Every single number good, the whole wrong | features mended one by one; judged on enlarged crops only | look at the whole head beside the video in the same crop, and at 45 and 90 px |
| Good in Blender, bad in the town | studio light and Cycles hide it: town shade is darker, eyes glow, hair turns grey | decide in Godot, in the real street; Blender or numpy pictures only to find errors fast |
| Rounds without progress | same method, new numbers | after two rounds without a visible step change the METHOD, not the number |
| The owner finds what the maker did not | maker praises half-done work | the maker names the faults first; another looks at the pictures |

## Eyes

| symptom | cause | cure |
|---|---|---|
| Eyes too small, sleepy | GNM's lids are too small (corners 9-18 px of 1080 short on each side) | lay the lid ring on lines read off the front picture |
| Narrow or deep-set, tired look | ball too far back or lids pulled in depth | bring ball and lids 1.5 mm forward, fill between brow and lid |
| Shards or holes from the side | ball 20 mm in radius behind both corners | radius 16.6 mm, foremost point near the lids, small cornea; measure each eye |
| White dots in shade and at night | whites brighter than the skin; glossy material | whites' L below the cheek's in shade; roughness .4, specular .03 |
| Two light points | painted light point plus specular | keep the painted one only |
| A stare | no blink, whole iris visible, eyes unlike | `blink.gd`; upper lid cuts the iris; same gaze and size on both sides |
| Black dots instead of lashes | tubes or hairs thinner than a pixel | one soft card an eye out of the photograph |
| Ledge under the eye | finished lid rims moved onto the ball | do not move finished rims; darken a strip along the upper rim |
| Blink leaves a slit | blink key of another person | make the key on these lids: rim rolls, strip under the crease keeps its height |

## Skin

| symptom | cause | cure |
|---|---|---|
| Clay, plastic | picture fully de-lit | keep most of ONE front photograph, even only the broad key light |
| White, flat, "not manly" | a man's soft shade evened away (L 63 -> 76 at the hollow, 49 -> 68 at the jaw) | put it back; measure Lab at 12-13 places against the video |
| Green, orange or grey patches | corrections per colour channel, clipped values, several corrections multiplied | correct luminance only; lower a too bright colour as a whole; clip before `uint8` |
| Muddy cheeks | grazing pictures mixed in | weight facing^5 or more; each place mostly from one picture |
| Puckered mouth corner, broad nostril at 45 | side picture used round the mouth | the front picture rules there, side pictures lose weight |
| Dirt on the forehead | fringe burnt into the skin | clean plate first; hair is geometry |
| Shine on nose and forehead twice | gloss in the picture and in the material | soften the broad gloss in the picture, let roughness make it |
| Lumps at nose and mouth | measured depth of small places is noise | depth from the profile outline plus the base's relief |

## Head shape

| symptom | cause | cure |
|---|---|---|
| Flat, odd head from GNM | GNM guessed the focal (1450 instead of 5850 px) | give our solved focal, fixed |
| Heavy or knobbed jaw (also on delivered models) | jaw corner too wide at mouth height; neck too thick | compare the jaw's edge row by row at 0 and 45; slim jaw and neck together; no bump at the corner |
| "Too wide" though measured right | missing light in the skin | measure the outline before changing it |
| Crude mesh stays crude after warping | warped an old mesh | take GNM's own mesh |
| Wrong ear, "camera is wrong" | ear hole misread | solve the side camera again first, let the lobe decide |

## Hair

| symptom | cause | cure |
|---|---|---|
| Feathers, scales, corduroy, loose dashes | hundreds of narrow cards with contrast | few smooth sheets whose columns follow the hair; thin strands in the picture |
| Saw-tooth or dotted edges | cut-out alpha | alpha 1 inside, soft edge, depth pre-pass |
| Wood grain, wet look | strand contrast or normal map too strong | contrast down; no normal map on long hair |
| Grey or plastic sheen | gloss in the picture and specular | specular .02-.06 |
| Blobs at 45 degrees | front picture stretched over the side | front plate to about 50 mm from the middle at most, then side locks |
| Doubled strands | pictures mixed | one picture a place |
| Black from the front | card normals sideways or triangles turned | give front locks their own facing; turn triangles to their normals |
| Helmet edge | fringe meets the side on one line | uneven, pointed, overlapping ends |
| Sky at the parting | smoothing moved the parting's row | leave that row alone |

## Body

| symptom | cause | cure |
|---|---|---|
| Torn hull | person sways, short turn | do not carve: ruler, tables, smooth unions |
| Square shoulders, lumps at the shoulder line | sleeve joined to the trunk at a corner | sloping shoulder: narrow the trunk upward, soft union with the sleeve |
| Dirty cloth | video kept as picture | colour and thin seams only; draw the rest by mm |
| Skin through sleeves and shoes when running | body under the cloth too thick or other weights | thin it, give it the cloth's weights |
| Everybody walks alike | one walk for all | own gait by sex and build (method under trial, not part of this skill) |

## Rules for faces, from the owner

**Women**: eyes symmetrical, same gaze and light point; upper lashes; a clear, narrow double lid; soft but visible brows; a smile that reaches the eyes; no plastic shine on forehead and nose. Never narrow or deep-set eyes.

**Men**: keep the video's form shading (hollow of the cheek, side of the jaw, temple); long narrow eyes, opening height to width about 1 : 3.5-3.7, iris cut by the upper lid; thick low brows; natural lips; a neck with muscles. Never white and flat.

**Both**: necks and shoulders slope, no lumps. Talking people keep still, no arm-waving. A new person is judged beside an accepted one in the same light.

## Still open (do not sell as solved)

- The skin tool leaves a hard patch at the brow's tail and at the outer corner of the eye when seen from 45-90 degrees in flat light; hair hides most of it.
- Base heads made with `base_from_gnm.py` carry fringe and shadow into forehead and neck, and show a gap under the jaw: clean plate and own neck needed.
- The chain has been taken to the end for one woman.
