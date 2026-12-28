---
name: turntable-person
description: Make a game-ready person (GLB with bones, expressions, far version) from two turntable videos, one of the body and one of the face, so that the face is plainly the same person. Use for a new NPC or story character from turntable videos, for mending face likeness (eyes, nose, skin, hair) of such a model, for fitting Google's GNM Head to a video, or for checking a person in a real scene of the target engine by day, shade and night.
---

# 回転動画 2 本から、ゲームの人を作る

**日本語のまとめ**：体の動画と顔の動画（1 周まわる）から、本人に見える・軽い・動く人物（GLB）を作る手順。
- 要は 4 つ：①形は Google の GNM Head を動画に合わせ、**形のほうを**正面の写真の線へ 1 px まで動かす ②肌は正面の写真を**そのまま**貼る（目・鼻・口・眉を描かない）③髪は毛の流れにそった大きな板に、細い毛の絵を貼る ④**実際のゲームシーンの中で**、小さく・日陰・夜に見て決める。
- 失敗と直し方は [LESSONS.md](LESSONS.md)、進め方と頼み方のひな形は [HARNESS.md](HARNESS.md)、道具は [scripts/README.md](scripts/README.md)、測った数字は [EXAMPLES.md](EXAMPLES.md)。
- 動画・写真・モデル・重みは、このフォルダに入れない。

## Read this first

1. Read LESSONS.md before you touch a face. Most of the time was lost on mistakes listed there.
2. The proven result is one woman (accepted by the owner in the town). Two short-haired men were accepted with an older chain (dense head, no GNM). A man through THIS chain has not been done: keep his form shading (LESSONS, men).
3. The tools hold numbers read by eye from one person. `person.json` holds most of them; the rest are listed in scripts/README.md, "Hand numbers". A new person needs all of them read anew.
4. Nothing is finished until it has been looked at in the running game.

## Inputs

| input | needed | what to check at once |
|---|---|---|
| face video, one turn, 1080 x 1440 or so | yes | does it turn 360 degrees or only 240-270? does it jump at a place? eyes open? note clean picture ranges |
| body video, one turn | yes | does the person sway, step, hold things? where do hands hide the clothes? |
| ideal picture from the owner | optional | it decides taste (hair, make-up); the video decides the identity |
| height in metres | yes | ask, or take the game's list; write it down as an assumption if guessed |

People must be clearly adult. Remove brand marks. Mirror a side that the video never shows and say so.

Set `TP_WORK` (folder of the people), `BLENDER`, `GNM_PYTHON`. Copy `scripts/person.example.json` to `TP_WORK/NAME/person.json`. The core chain needs nothing else: its output is the two GLBs (near and far), which any engine reads. Only the optional in-engine judging and integration (stage 11's film route, [integration/GODOT.md](integration/GODOT.md)) also needs `TP_REPO` (the target project's checkout) and the engine program (`GODOT` in the proven integration).
`python scripts/checks/preflight.py NAME` tells at any time what is there and what comes next. Below, `S/` = `scripts/`.

## The pipeline

Work in this order. Do not start a stage before the one above passes. Freeze what passed (copy to `best/<stage>/`).

### 1. Videos and cameras
- **Goal**: every picture's camera (turn, tilt, place, size) and marks in space, in mm; eyes' level is y = 1549.48.
- **Do**: `S/chain/normalise.py IN OUT --eyes ...` (same framing for everybody) -> set `video` in person.json from a contact sheet -> `S/chain/frames_np.py NAME` -> `face_points.py` (6 min, 2 GB) -> `recentre.py` -> `midline.py` -> read marks with `zoomgrid.py` -> `lm_ba.py` -> `pictures.py`.
- **Look at**: `head/outline.png` (matte), `f/sheet.jpg`, `overlay.py` later on.
- **Pass**: flow points miss about 0.5 px or less; `lm_ba.py` median miss below 4 px of the 1080 picture in every view; turn steps even; left and right marks mirror each other.
- **Fails**: *arms carved away, twice the miss* -> `turn` has the wrong sign (0.65 px against 0.31 px in one case). *Video restarts midway* -> use one clean run (`from`, `to`) and give the rough `yaw` table. *Focal unknown* -> try 3000, 3900, 5000 px (720 px wide picture) and keep the least miss with a plausible head depth.

### 2. GNM Head, one identity over 12-20 pictures
- **Goal**: a clean head topology with the person's broad shape and 68 expression shapes.
- **Do** (in GNM's own environment): `S/gnm/step1.py NAME`, `step2.py`, `step3.py`, once `expressions.py`; then with our python `S/gnm/align.py NAME`. About 20-25 minutes on four cores without a graphics card.
- **Settings**: `gnm.focal` = OUR solved focal in px of the full picture, held fixed. Identity prior 0.02, 2000 steps. Frames spread over -95..+95 degrees, eyes open, mouth quiet.
- **Pass**: landmarks median about 1 px (1.4 at 90 degrees); cameras differ below 12 px rms, except single bad pictures (drop those); identity values below about 3.
- **Fails**: *GNM estimates the focal itself* -> 1450 px instead of 5850, identity values of 10: a wrong, flat head. *Eyes too small* -> normal for GNM, mended in stage 3; do not trust its lids.

### 3. Move the MESH onto the photograph's lines
- **Goal**: lids, crease, nostrils, lip line, mouth corners, jaw and profile of the mesh lie where the front, 45 and 90 degree pictures have them. The picture is never bent to the mesh.
- **Do**: a base head in `NAME/base` (depth, ears, neck, skull): an older head of this person, or `S/gnm_head/base_from_gnm.py NAME`. Then `S/gnm_head/shape.py NAME`. Check with `S/gnm/measure.py` and `S/checks/face_sheet.py NAME sheet.jpg`.
- **Rules**: eyeball radius 16.6 mm with a cornea; the lid ring lies ON the ball along the read lid lines; a real fold for the double lid (0.6-0.7 mm); each eye on its own lines first, levelled later.
- **Pass**: at the lids, crease, nostrils and lip line within 1 px of the 720 px picture (1.5 px of 1080); jaw mean below 2 px of 1080; profile mean below 3 px; no turned triangles outside the hidden eye sockets.
- **Fails**: *lids crumple at the corner* -> smooth 7 mm round it, do not pull single points. *Face looks wide* -> measure first; it was within 2-4 px, the missing shade was the fault.

### 4. Lay the photograph on, unaltered
- **Goal**: skin that IS the front photograph. It rules wherever the front camera sees (all of eyes, nose, mouth, brows). Side pictures only where it does not: 45 for the cheek's side, 90 for temple, ear and neck.
- **Do**: `S/gnm_head/skin.py NAME`.
- **Allowed**: broad tone matching (sigma 36 px or more), strands of hair taken off the forehead, softening the broad gloss on nose bridge and forehead. **Forbidden**: painting lids, lashes, brows, nostrils, lips; evening out a man's face.
- **Look at**: `face_sheet.py` (flat light): video and model must be hard to tell apart at 0 degrees.
- **Pass**: in flat light |dL| below 2 (an aim, 4 is the limit) at 12 places (`S/checks/tone.py`); brows and lash lines not doubled; no seam at 30-60 degrees.
- **Fails**: *fringe baked into the forehead* -> make a clean plate first (fill strands from skin beside them). *Cut-off patch at the brow's tail or the outer corner of the eye* -> the brow and eye windows of `skin.py` end too hard: widen and feather them, or continue the brow with its own columns.

### 5. Eyeballs and lash card
- **Goal**: iris, white and lashes from the same photograph, on the ball. Made by `skin.py` (pictures) and `keys.py` (meshes).
- **Pass**: both eyes the same gaze, iris size and light point; iris about 19 degrees on the ball; whites NOT brighter than the skin in shade (measured L 57 in the picture; roughness 0.4, specular 0.03: the light point is painted). Upper lashes one soft card an eye.
- **Fails**: *staring* -> whites too light or iris fully visible: let the upper lid cut it, darken the whites with the material. *Two light points* -> specular too high.

### 6. Expressions and the inside of the mouth
- **Do**: `S/gnm_head/reduce.py NAME` once for everybody, then `S/gnm_head/keys.py NAME`: 14 keys (jawOpen, blinks, smiles, brows, cheek squint, mouthClose, pucker), teeth, gums, tongue.
- **Look at**: neutral, half blink, blink, smile, jaw open, brows up and down, front and 45 degrees, in hard sun.
- **Pass**: at blink 1.0 no pixel of the ball shows; the lid keeps its crease height while it rolls; teeth never come through the lips; a slight smile reaches the eyes.
- **Fails**: *blink copied from another person does not close* -> it must be made on this person's lids.

### 7. Hair: smooth sheets along the flow
- **Long or half-long hair**: one outer sheet a side whose columns ARE the way of the hair (hairline to nape, parting to hem), a darker inner sheet, some 40-50 flying hairs. The picture is thousands of thin strands painted upright; alpha 1 inside, soft only at the edges and pointed ends (4-6 mm). Example: `S/reference/hair_parted/crown.py`.
- **Short hair**: the video itself on a shell, each place from ONE best picture, a few hundred low wide locks that take their colour from the shell. Example: `S/reference/hair_short/`.
- **Pass**: at 90 px face width the hair is one body with soft gloss; at the parting no sky, no step; from behind and in profile the outline follows the video within 5 mm; no comb over the cheek.
- **In the engine**: transparency *depth pre-pass* for the hair with soft edges, specular 0.02-0.06, roughness 0.55-0.75 (material values; the proven Godot setup is in integration/GODOT.md).

### 8. Body and clothes
- **Pick one**: (a) carve from the body video when the person stands still (`S/reference/body_man/`); (b) when she sways or the turn is short, read widths and depths on a mm ruler and build smooth forms (`S/reference/body_woman/`); (c) take a finished body from your own project and reshape it.
- **Pass**: outlines within 5 mm of the video at 0, 90, 180; cloth redrawn (colour and thin seams from the video, buttons, pockets and seams by mm), no video blotches; walk, run, scared, fall without skin through cloth.
- Neck: an own ring down into the collar; head and neck one tone across the seam.

### 9. Reduce

| part | near, triangles | far, triangles |
|---|---|---|
| face (GNM reduction) | 12,600 | 1,340 |
| eyes, lashes, mouth inside | 3,000 | 80-240 |
| hair | 14,000-15,500 | 2,000-2,300 |
| clothes and shoes | 11,000-11,600 | 2,900-3,000 |
| arms, hands, neck | 6,000 | 900 |
| **all together** | **about 48,000-55,000** | **about 7,000-8,700** |

File: at most 5.5 MB (1024 x 1024). Pictures: face 1536 or 1024, clothes 1280 or 1024, hair 1024-1536, normal maps 1024 or less. Dense at lids, lips, nose; sparse on the skull (cut away what lies deeper than 20 mm under the hair). `S/checks/glb_info.py FILE --most 5.5`.

### 10. Export and materials
- Export the two GLBs (near and far) from Blender; skeleton, shape keys and animation clips travel inside the file, so any engine that reads glTF can use them. A worked export that handles colours at the points is `S/reference/body_woman/export_c.py`. Check the result with `S/checks/glb_info.py` (the stage 9 budget) and by loading it in your engine or a glTF viewer.
- **One global gain** for the face picture (example: 0.62, 0.56, 0.52 linear) and nothing else. No local corrections to please one lamp.
- A real scene's sun is strong and its shade darker than a test scene: judge the gain in the scene, not in the studio.
- How the person is lit at night, and whether they blink in the engine, belongs to the host project, not to the GLB. In the project this was proven in (Godot), a night-fill script gives these people 2.6 times the others' share of the street light and a blink script makes them blink near the camera; the whole Godot integration — post-import material settings, night fill, blink, registration, filming — is written up as an optional example in [integration/GODOT.md](integration/GODOT.md). Whatever your engine, look at the face in a real scene at night before calling it done, or faces will sit darker at night and never blink.

### 11. Look in a real scene
- **Do**: put the GLB in a real scene of the target engine — real sun, real shade, a night setup — standing and, if the project animates them, walking; take stills by day and night. Make small views with `S/checks/small_view.py`: 45, 90 and 180 px face width beside the video's crop at the same size. One proven way to take these stills in Godot (register the person in the project's character registry, then `S/run/people_film.py`) is written up in integration/GODOT.md; any equivalent scene check in your engine serves.
- **Pass, at every size**: sun, shade and night: skin not grey, not orange; eyes dark and calm, no white dots; brows visible; mouth not a dark line; hair one body; no black holes at neck or behind the ears; walking as a person of that sex and age.
- **Also**: near (face fills the picture) front, 45, 90, blink; and beside an accepted person in the same light.

### 12. The owner's word
Send few pictures: video | now, same crop, large; and small stills from the scene. Name the remaining faults yourself, worst first. No film before the eyes are right in stills. The owner decides; numbers do not overrule him.

## Definition of done
- [ ] face_sheet at 0, 45, 90: the same person at first sight, by a judge who did not make it
- [ ] all 14 expressions looked at, blink closes
- [ ] 45, 90, 180 px in sun, shade and night in a real scene
- [ ] walk, run, scared, fall: nothing pokes through
- [ ] budget table kept; both GLBs load clean in the target engine or a glTF viewer
- [ ] credits entered: Google GNM (Apache 2.0) and its tongue mesh (MIT, (c) 2022 Salvador Medina) in the project's credits
- [ ] `S/checks/clean_check.py` run on whatever goes to GitHub; videos and photographs stay out
- [ ] RESUME.md says how to build it again
