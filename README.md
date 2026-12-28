# turntable-person

**Two turntable videos in — a game-ready person out.**

A portable skill for AI coding agents (Claude Code, Codex): from one
full-body turntable video and one face turntable video, build a person who is
plainly the same person — a GLB with bones, motions, 14 expressions and
a blink, plus a far (low-poly) version — inside **any** repository and for
**any** engine: GLB (glTF) is the common format of Godot, Unity, Unreal,
Blender and the web.

日本語：体の回転動画と顔の回転動画の 2 本から、本人に見える・軽い・動く人物（GLB）を、
どのリポジトリでも作れるようにした手順書一式。

## Inputs

| input | spec |
|---|---|
| body video | whole body, one full 360° turn, about 12 s, vertical 3:4 (about 1080 x 1440), statue-still |
| face video | head to collarbones, one full 360° turn, about 12 s, vertical 3:4, gaze fixed ahead of the head, mouth quiet |
| height | in metres |

Full spec and what to check on arrival: [SETUP.md](SETUP.md) §7. Adults only;
no real logos on clothes, bags or ties.

## Outputs

- near GLB: 48,000-55,000 triangles, skeleton, 6 motions, 14 expressions, blink
- far GLB (`_low`): at most 8,700 triangles
- file at most 5.6 MB
- a comparison sheet (video | model: front, oblique, side, back; face and
  full body) and an honest list of the remaining faults, worst first

## How it works, in four lines

1. Shape: fit Google's GNM Head to the videos, then move **the mesh** onto the
   front photograph's lines, to within a pixel. Never bend the picture to the
   mesh, never paint a feature.
2. Skin: lay the front photograph on **unaltered**. Eyes, nose, mouth and
   brows come from the photograph, not from a brush.
3. Hair: a few smooth sheets along the flow of the hair, with a strand picture
   on them — not hundreds of narrow cards.
4. Judge it **in the real game scene**: small, in shade, at night. A studio
   render passing means nothing.

Organisation (one maker a part, round limits, a separate judge, freeze what
passed) is in [HARNESS.md](HARNESS.md); the failures that cost the most time
are in [LESSONS.md](LESSONS.md) — read it before touching a face. Measured
numbers from the proven run are in [EXAMPLES.md](EXAMPLES.md).

## Get it

Download the ZIP from GitHub, or clone this repository, and copy the folder
into your own repository (for example as `skills/turntable-person/`). The
skill folder is self-contained and stays read-only while you work; the
people you make live in your project, not here.

## Start

1. [SETUP.md](SETUP.md): Python tools, Blender, and Google GNM
   (fetched separately, Apache 2.0 — weights are **not** in this repo).
   No engine is required for the core chain; Godot 4.5.1 appears only in
   the optional integration ([integration/GODOT.md](integration/GODOT.md)).
2. Paste the brief in [START.md](START.md) to your agent, with the person's
   name, height and the two videos attached.
3. The agent follows [SKILL.md](SKILL.md) stage by stage. Point your repo's
   AGENTS.md / CLAUDE.md at the skill (line in HARNESS.md) so any later
   session finds it.

## Structure

```
SKILL.md       the 12 stages, with pass/fail for each
LESSONS.md     what failed, why, and the cure (faces, skin, hair, body)
HARNESS.md     how the work is organised; brief templates per part
EXAMPLES.md    measured numbers of the proven run
SETUP.md       prerequisites, GNM, environment variables, input spec
START.md       the fill-in brief to paste to an agent
scripts/       the tools (chain, gnm, gnm_head, checks, run) and worked
               reference examples — see scripts/README.md
integration/   optional engine integrations; GODOT.md is the proven one
NOTICES        third-party attributions (GNM, tongue mesh)
```

No videos, photographs, models or GNM weights are in this repository, by
design: they belong to your project, and the GNM weights are Google's to
distribute. The `scripts/reference/` folders are worked examples of one
person each — read them for the method; every number in them must be read
anew for a new person.

## Origin

Extracted from the production skill of a real game project, where this chain
produced an accepted in-game woman (and, with an older chain, two men), and
generalised: personal paths, the original project's layout and its people's
names were replaced by environment variables and generic donor names
(`TP_WORK`, `TP_ASSETS`, `TP_PORTRAIT_TOOLS`, … — see SETUP.md §5). The
technical substance — the GNM fitting procedure and its focal-length lesson,
the eye/skin/hair rules, the budgets, the harness — is unchanged.

## License

MIT (see [LICENSE](LICENSE)), except the parts that are not ours to license:
Google GNM is Apache License 2.0 and the tongue mesh inside GNM's head is
MIT, Copyright (c) 2022 Salvador Medina — see [NOTICES](NOTICES). Credit both
in your game's credits.
