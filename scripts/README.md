# scripts

日本語：道具の順番と、**どれをこの形で動かして確かめたか**。動画・モデル・重みは入っていない。

## Set up

```
python -m venv tp && (Windows) tp\Scripts\activate | (Linux) . tp/bin/activate
pip install -r requirements.txt
```
Environment: `TP_WORK` (folder that holds one folder a person), `PYTHONUTF8=1`, later `BLENDER`, `TP_LOCK`, `TP_ASSETS`, `GNM_PYTHON`. Only the Godot integration examples (below) also need `TP_REPO` and `GODOT`. Host-project overrides (`TP_PORTRAIT_TOOLS`, `TP_TURNTABLE_TOOLS`, `TP_FILM_GD`, `TP_BLINK_GD`, `TP_NPC_JSON`, `TP_FILM_ARGS`) are listed in the top-level SETUP.md.
Copy `person.example.json` to `TP_WORK/NAME/person.json` and `marks.example.json` to `TP_WORK/NAME/marks.json`; every number in them belongs to one woman and must be read anew.

**GNM** (not copied here): https://github.com/google/GNM , package google-gnm 3.0.0, commit `69a73d4e70c0daacdb2af9e71cc8e52260868781` (21 Dec 2026), Apache License 2.0. Weights: head V4, landmark and GMR models ViT-Large, fetched by GNM itself at the first run (about 3.5 GB with the environment). Read its licence yourself before you fetch.
```
git clone https://github.com/google/GNM && cd GNM && git checkout 69a73d4e70c0daacdb2af9e71cc8e52260868781
python -m venv ../gnm_venv ; activate it ; pip install -e ".[predict]"
```
`GNM_CACHE_DIR` = where the weights lie (default: the user's cache folder). Tested with jax 0.12.2, tensorflow 2.22.1, numpy 2.5.5 on Windows; Linux not tried.
Credits to show in the game: Google GNM, Apache 2.0; the tongue in GNM's mesh, MIT, Copyright (c) 2022 Salvador Medina. (The mouth inside made by `mouth_parts.py` is our own; GNM's jaw movement is used.)

## Order

| step | call | environment |
|---|---|---|
| framing | `chain/normalise.py IN OUT --eyes LX LY RX RY` | ours |
| cameras | `chain/frames_np.py NAME`, `face_points.py NAME`, `recentre.py NAME`, `midline.py NAME`, `zoomgrid.py ...` (read marks), `lm_ba.py NAME`, `pictures.py NAME` | ours |
| GNM | `gnm/step1.py NAME`, `gnm/step2.py NAME`, `gnm/step3.py NAME`, once `gnm/expressions.py` | GNM's |
| into our space | `gnm/align.py NAME` | ours |
| base head | older head into `NAME/base`, or `gnm_head/base_from_gnm.py NAME` | ours |
| face | `gnm_head/shape.py NAME`, `skin.py NAME`, once `reduce.py NAME`, `keys.py NAME` | ours |
| checks | `gnm/measure.py NAME`, `checks/face_sheet.py NAME OUT.jpg [--before DIR]`, `tone.py`, `small_view.py`, `compare_sheet.py`, `glb_info.py`, `preflight.py` | ours |
| hair, body | adapt a file of `reference/` | ours, Blender |
| export | Blender glTF export (worked copy: `reference/body_woman/export_c.py`); a host project's own export + load test is integration | Blender |
| in-engine check (integration example) | `run/people_film.py --people NAME --out DIR` | Godot |
| before a push | `checks/clean_check.py FOLDER [WORD ...]` | ours |

Files of a person: `person.json marks.json cams.json [cams_fix.json] head/ f/ gnm/ base/ shape.npz m/parts m/img far/ keys.npz`. Space: mm, y 1549.48 between the eyes, x = the person's left, z forward; part files in metres.

## Tested as packaged (28 Dec 2026, Windows)

| script | how |
|---|---|
| `gnm/align.py`, `gnm_head/skin.py`, `keys.py`, `reduce.py`, `chain/lm_ba.py` | run on the woman's data: results identical to the original's, to the last digit |
| `gnm/step3.py`, `gnm/expressions.py` | run in GNM's environment: same meshes (differences below 0.00001 mm) |
| `gnm/measure.py`, `checks/face_sheet.py` | run, output looked at |
| `gnm_head/base_from_gnm.py`, then `shape.py` (2 of 6 rounds), `skin.py`, `keys.py` | run through and looked at: features sit right; forehead, neck and jaw's underside need the cleaning named in LESSONS.md. `shape.py` on a hand-made base: only the original was run |
| `chain/normalise.py`, `pictures.py`, `zoomgrid.py` | run on a small made-up video |
| `checks/*`, `run/run_locked.py` | run (time limit, busy lock and normal end tried) |
| `run/people_film.py` | `--dry` only; the commands are those of the script used today (Godot integration example, not core) |
| `gnm/step1.py`, `step2.py` | `--help` only (heavy); changed only in how they get their settings |

## Only copied (they compile; not run from here)

- `chain/frames_np.py face_points.py recentre.py midline.py overlay.py profile_over.py hc_*.py tt.py`: unchanged but for the shared settings file.
- `reference/**`: worked examples of ONE person each. Paths come from `TP_WORK`, `TP_ASSETS`, `TP_REPO`, `GODOT`; shapes, picture numbers and colours are that person's. They also read files that are **not in the repo** (under `TP_ASSETS`): an accepted donor woman's game meshes and rig (`donor_woman/body/game`, `donor_woman/body/rig/model.json`) and a dense male donor head (`donor_man`). Put `scripts/chain` on `PYTHONPATH` for them. Read them for the method. Orders:
  - `body_woman`: garments, low (Blender), bake, game_head, thin (Blender), assemble, assemble14, export_c (Blender), fit_chest, look
  - `body_man`: st_body_frames, carve, fit_body, marks, garments, low (Blender), bake, game_head, thin (Blender), assemble, look
  - `hair_parted`: apply (calls crown and skin15), look15
  - `hair_short`: geo2, paint2, hair3 (settings r2_example.json)

## Integration examples: what a host project provides (not in this repo, not core)

The core chain ends at the exported GLBs; nothing below is needed to make a
person. The scripts named here are one project's (Godot's) way of judging
and using a finished person in-engine — examples to adapt to your engine,
written up in [../integration/GODOT.md](../integration/GODOT.md).

In the project this was proven in, the host provides: a portrait tools folder (`TP_PORTRAIT_TOOLS`, default `TP_REPO/tools/characters/portrait`) holding the GLB export, a load test, the person build, a stills renderer (`people_look.gd`) and a scene-light rig, plus a post-import script that applies the material settings the export writes onto the nodes; a night-fill script; and the film script, blink script and character registry that `run/people_film.py` drives (`TP_FILM_GD`, `TP_BLINK_GD`, `TP_NPC_JSON`). `people_film.py` says so if they are missing. The `look.py` / `look15.py` files inside `reference/` are the same kind of example: they drive a Godot host's `people_look.gd` stills renderer. The two `reference/*/game_head.py` examples also import `body_lib.py` (a `seat()` helper) from a sibling tools folder: `TP_TURNTABLE_TOOLS`, default the portrait folder's `../turntable`.

## Hand numbers

In `person.json`: `video` (crop, focal, per_metre, eye_v, clean run, yaw table, middle, ear), `refit` (32 marks, lids, iris, jaw edge), `three` (front, 45, 90 degree pictures), `gnm`, `hand` (axis, rows of the side outlines, chin and lip lines, crease), `hairline`.
Still inside the code, true for the framing that `normalise.py` makes:
- `skin.py`: windows of brow, eye, forehead strands, nose and mouth (px of 1080 x 1440); hair colour at the hairline.
- `shape.py`: `fuller()` (fullness round the eyes), depth weights, forward shift.
- `keys.py`: rest smile .13, nose 7.5 % narrower and 2 mm of cheek: this woman's taste settings, `rest` near the top. Set them to 0 first.
- The side pictures are taken from the side where the face looks to the picture's LEFT (negative yaw). A video that shows only the other side: mirror it first.
