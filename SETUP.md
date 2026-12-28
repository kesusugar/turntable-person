# SETUP: what you need before the first person

日本語：道具と環境の用意。動画・写真・モデル・GNM の重みはこのリポジトリには入っていない（入れない）。

## Machine

The proven run was a laptop: 4 cores, 16 GB, no graphics card used before the
in-engine stage. The GNM fit takes about 20-25 minutes on such a machine; the
rest of the chain about 15 minutes plus the time to read marks by eye. Filming
in an engine (the optional integration, §3) needs a display and a graphics
card.

## 1. The tools in `scripts/` (our environment)

Python 3.12.

```
python -m venv tp && (Windows) tp\Scripts\activate | (Linux) . tp/bin/activate
pip install -r scripts/requirements.txt
```

`scripts/requirements.txt` holds: numpy, scipy, opencv-python (all video
reading is OpenCV — no ffmpeg needed), numba, scikit-image, Pillow.
Set `PYTHONUTF8=1` on Windows.

## 2. Blender

A current Blender, called in the background:
`blender -b --factory-startup --python SCRIPT.py -- ARGS`. The body, hair and
export steps run inside it (`bpy`). Set the `BLENDER` environment variable to
its program.

## 3. An engine (optional — integration only)

The core chain ends at the two GLBs and needs **no engine**: Blender writes
them, and any glTF loader can check them. An engine is needed only for the
optional last step — judging and using the person inside a real scene
(SKILL.md stage 11) — and each engine's integration is the host project's
own work.

The one integration written up here is Godot 4.5.1: set `GODOT` to its
program (the console build on Windows); it was used for the load test, the
stills renderer and the in-game filming. See
[integration/GODOT.md](integration/GODOT.md) for what a Godot project must
provide. Unity, Unreal or another engine: same idea, your own equivalents.

## 4. Google GNM (not included — fetch it yourself)

The face fit uses Google's GNM Head. **GNM and its weights are not in this
repository.** Get GNM from https://github.com/google/GNM — it is Apache
License 2.0; read the licence yourself before you fetch. The version this
skill was proven with: package google-gnm 3.0.0, commit
`69a73d4e70c0daacdb2af9e71cc8e52260868781`.

```
git clone https://github.com/google/GNM && cd GNM && git checkout 69a73d4e70c0daacdb2af9e71cc8e52260868781
python -m venv ../gnm_venv ; activate it ; pip install -e ".[predict]"
```

On its first run GNM downloads its own weights (head V4; landmark and GMR
models, ViT-Large; about 3.5 GB with the environment) into its cache:
`GNM_CACHE_DIR` says where (default: your user cache folder). Set `GNM_PYTHON`
to the python of that venv — stages under `scripts/gnm/` run with it, the rest
with ours. Tested with jax 0.12.2, tensorflow 2.22.1, numpy 2.5.5 on Windows;
Linux not tried.

One part of GNM's head mesh, the tongue, is MIT licensed, Copyright (c) 2022
Salvador Medina. Both attributions go in your game's credits and in this
repo's NOTICES file: Google GNM (Apache 2.0) and the tongue mesh (MIT).

## 5. Environment variables

| variable | what it is |
|---|---|
| `TP_WORK` | folder that holds one folder per person (`NAME/person.json` etc.) |
| `TP_ASSETS` | your own asset store the `reference/` examples read donor meshes from (not shipped) |
| `TP_REPO` | checkout of the project the person will live in (Godot integration only) |
| `BLENDER` | Blender program |
| `GODOT` | Godot 4.5.1 program (Godot integration only) |
| `GNM_PYTHON` | python of the GNM venv |
| `TP_LOCK` | shared lock folder for heavy jobs (`scripts/run/run_locked.py`) |
| `TP_PORTRAIT_TOOLS` | your project's portrait tools folder (default `TP_REPO/tools/characters/portrait`; host project — Godot integration) |
| `TP_TURNTABLE_TOOLS` | folder holding `body_lib.py` for the two `reference/*/game_head.py` examples (default: the portrait folder's `../turntable`; host project — Godot integration) |
| `TP_FILM_GD` | your project's film script (default `TP_REPO/scripts/people_film.gd`; Godot integration only) |
| `TP_BLINK_GD` | your blink script (default `TP_REPO/scripts/blink.gd`; Godot integration only) |
| `TP_NPC_JSON` | your character registry (default `TP_REPO/characters/npc/npc.json`; Godot integration only) |
| `TP_FILM_ARGS` | extra arguments passed through to your film script (Godot integration only) |
| `GNM_CACHE_DIR` | where GNM keeps its weights |

## 6. What your project must provide (integration only)

The core chain needs nothing from the host project beyond a place to put the
two GLBs. Only the optional integration — judging and using the person
inside an engine — drives tools of the project the person will live in;
they are not shipped here. For the proven Godot integration the host
project provides (full write-up: [integration/GODOT.md](integration/GODOT.md);
another engine needs its own equivalents):

- a portrait tools folder: GLB export, a load test, the person build, a stills
  renderer, a scene-light rig, and a **post-import script** that applies the
  material settings the export writes onto the nodes (without it, hair edges
  and speculars are wrong);
- a **night fill**: in the proven project these people get 2.6 times the
  others' share of the street light at night;
- a **blink** near the camera (the film script uses it too);
- a film script that places named people in a real scene, walking and
  standing, by day and night, and writes stills — plus the character registry
  the names are checked against.

The `scripts/reference/` examples also read donor material under `TP_ASSETS`
(an accepted donor woman's game meshes and rig, a dense male donor head, the
two worked people's best heads). Those are one project's assets; read the
examples for the method and point them at your own donors.

## 7. The two videos (input spec)

Per person, two videos. Nothing else is needed to start.

| | body video | face video |
|---|---|---|
| content | the whole body, head to shoes, one full turn | head and neck (down to the collarbones), one full turn |
| turn | one complete 360°, even speed, ending on the starting front pose | the same |
| length | about 12 s | about 12 s |
| frame | vertical 3:4, about 1080 x 1440 | vertical 3:4, about 1080 x 1440 |
| the person | stands like a statue: no sway, no step, arms in a relaxed A-pose, nothing held | head, neck and shoulders turn as one; gaze fixed straight ahead of the head (does not follow the camera); mouth closed and quiet; **no blinking** if you can manage it; eyes open |
| light and background | plain background, soft even light from the front | the same |

People must be clearly adult. Clothes, bags, ties: no real logos or brand
marks. Note at once: does each video really turn 360° or only 240-270°, does
it jump anywhere, where are the clean ranges. You also need the person's
**height in metres** (ask; if you guess it, write it down as an assumption).

## 8. First run

```
copy scripts/person.example.json to TP_WORK/NAME/person.json
copy scripts/marks.example.json  to TP_WORK/NAME/marks.json
python scripts/checks/preflight.py NAME
```

`preflight.py` tells at any time what is there and what comes next. Every
number in the example files belongs to one woman and must be read anew for a
new person — that reading is the work; the scripts only hold the method.
Then follow SKILL.md stage by stage, with LESSONS.md read first and
HARNESS.md as the way of working. START.md is the brief to hand the agent.
