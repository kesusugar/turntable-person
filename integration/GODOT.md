# Integration example: Godot

日本語：任意の連携例（Godot 4.5.1）。本体のパイプラインは GLB 2 本で終わり、
エンジンは要らない。ここは「実ゲームの中で判定し、そのまま使う」ための
ホストプロジェクト側の用意を、証明済みの 1 例として書いたもの。

The core chain in [SKILL.md](../SKILL.md) ends at the two GLBs (near and
far). **No engine is required for it** — Blender writes glTF, and Godot,
Unity, Unreal, Blender and the web all read it. This file collects everything
that is specific to *one* host engine, Godot 4.5.1 — the engine of the
project this skill was proven in — as an **optional** integration example.
If your project is another engine, build your own equivalents of the pieces
below; the core stages do not change.

## What a Godot project must provide

These are tools of the game the person will live in; they are not shipped
in this repository.

- **A portrait tools folder** (`TP_PORTRAIT_TOOLS`, default
  `TP_REPO/tools/characters/portrait`) holding the GLB export, a load test,
  the person build, a stills renderer (`people_look.gd`) and a scene-light
  rig — plus a **post-import script**: the export writes each material's
  Godot settings onto the GLB's nodes, and the GLB's `.import` must run a
  post-import script that applies them, else hair edges and speculars are
  wrong.
- **A night fill**: in the proven project these people get 2.6 times the
  others' share of the street light at night. Without an equivalent, faces
  sit darker at night than the rest of the town. (Measured: EXAMPLES.md,
  "Night share of the street light: 2.6 x".)
- **A blink** near the camera (`TP_BLINK_GD`, default
  `TP_REPO/scripts/blink.gd`): the GLB carries the blink expression key;
  something in the engine must play it, or the person never blinks. The
  film script below uses it too.
- **A character registry** (`TP_NPC_JSON`, default
  `TP_REPO/characters/npc/npc.json`): the film script checks the names it
  is given against the registry, so register the person there first.
- **A film script** (`TP_FILM_GD`, default `TP_REPO/scripts/people_film.gd`,
  extra arguments via `TP_FILM_ARGS`) that places named people in a real
  scene, walking and standing, by day and night, and writes stills.

## Filming a finished person (SKILL.md stage 11, the Godot way)

```
register the person in TP_NPC_JSON
python scripts/run/people_film.py --people NAME --out DIR
```

`people_film.py` drives the project's `people_film.gd` through
`run/run_locked.py` (one Godot at a time, `TP_LOCK`). It needs `TP_REPO`
(the Godot project's checkout) and `GODOT` (4.5.1, the console program on
Windows), a display and a graphics card. About 10 minutes a person. The
stills it writes are what SKILL.md stage 11 is judged on; the small views
beside the video come from `scripts/checks/small_view.py`.

The `look.py` / `look15.py` files inside `scripts/reference/` are the same
kind of integration example: they drive a Godot host's `people_look.gd`
stills renderer for one part at a time.

## Material notes (Godot)

- Hair: transparency **depth pre-pass** with soft edges; the material
  values that passed in the town (roughness, specular per part) are
  measured in [EXAMPLES.md](../EXAMPLES.md), "Materials that passed in the
  town" — its "specular in Godot" column is these settings.
- The face picture takes **one global gain** and nothing else (SKILL.md
  stage 10); in the proven project the gain was applied through the
  material settings the post-import script restores.

## `.gdignore`

If you copy this skill folder **inside** a Godot project, Godot will try to
import its scripts and pictures. Copy `integration/.gdignore` to the skill
folder's root as `.gdignore` so the engine leaves the folder alone. Outside
a Godot project the file means nothing.

## Extra definition of done (Godot projects only)

On top of SKILL.md's list:

- [ ] the project's load test passes on both GLBs
- [ ] the game log is without SCRIPT ERROR with the person in the scene
- [ ] credits entered: Google GNM (Apache 2.0) and its tongue mesh (MIT,
      (c) 2022 Salvador Medina) in the game's credits

## Environment variables (this integration only)

| variable | what it is |
|---|---|
| `TP_REPO` | checkout of the Godot project the person will live in |
| `GODOT` | Godot 4.5.1 program (console build on Windows) |
| `TP_PORTRAIT_TOOLS` | the project's portrait tools folder (default `TP_REPO/tools/characters/portrait`) |
| `TP_TURNTABLE_TOOLS` | folder holding `body_lib.py` for the two `reference/*/game_head.py` examples (default: the portrait folder's `../turntable`) |
| `TP_FILM_GD` | the project's film script (default `TP_REPO/scripts/people_film.gd`) |
| `TP_BLINK_GD` | the blink script (default `TP_REPO/scripts/blink.gd`) |
| `TP_NPC_JSON` | the character registry (default `TP_REPO/characters/npc/npc.json`) |
| `TP_FILM_ARGS` | extra arguments passed through to the film script |
