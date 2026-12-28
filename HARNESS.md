# HARNESS: how the work is organised

日本語：同じ所を回らないための進め方。1 つの部分に 1 人・短い指示・回数の上限。いつも同じ比べる絵。作った人とは別の目で見る。受け入れた所は凍らせる。

## Rules

1. **One maker a part, one person at a time.** Parts: cameras, face, hair, body, game check. Parallel makers of whole people burnt tokens (each re-reads its long history) and waited for the same machine.
2. **Short brief, fresh agent.** The brief names goal, files, limits, the sheet to deliver. History lives in RESUME.md, not in the conversation.
3. **Round limit.** Face 4, hair 4, body 3, mend 2. A round = change, build, sheet, verdict. At the limit: stop, report the honest state.
4. **Two rounds without a visible step: change the method** (write the new one in a line before starting), not the numbers.
5. **Fixed comparison sheet**: video | before | now, same crop, same size: 0, 45, 90, eyes enlarged, 90 px, 45 px. Never change the crop between rounds.
6. **A judge who looks himself** (not the maker, not told what the maker thinks): lists faults worst first, each with a place and a cure or "unknown"; answers "the same person at first sight?" yes or no. He opens the pictures at full size and checks their file times (old sheets were judged three times).
7. **Numbers beside pictures**: Lab at 12 places, px to the lines, triangles, MB. A number can fail a round; only a picture can pass it.
8. **Freeze what is accepted**: copy to `best/<part>_<n>/`, list it under FROZEN. Later stages must not change it.
9. **One queue, one lock**: heavy jobs (Blender, Python above 20 s) one after another, one Godot at a time through `scripts/run/run_locked.py` with a shared lock folder. Never delete another's lock; never end processes you did not start.
10. **File ownership**: each maker writes only into its own folder; the game checkout is changed by the leader alone.
11. **Watchdogs**: every job has a time limit and ends by itself; every Godot script quits when it fails.
12. **Backups**: scripts and best states also outside the scratch folder, at the end of every accepted part.
13. **Honest reports**: what was looked at, what is still wrong, what was not tried.

## RESUME.md (one a part, under 40 lines, rewritten, not appended)

```
# NAME / PART, state of DATE TIME
USE: best/face_3 (what the next stage takes)
FROZEN: eyes, nose, mouth (owner, DATE)
BUILD: commands in order, minutes
HAND NUMBERS: file and name
LOOK AT: sheet.jpg (time)
OPEN, worst first: 1 ... 2 ...
NEXT: one step
TRIED AND DROPPED: method -> why
```

## Brief templates (fill in the capitals, paste)

**Face**
```
Make the FACE of PERSON after this skill's SKILL.md stages 2-6. Read LESSONS.md first.
Folder: WORK/PERSON (you own it). Cameras are done: cams.json. Limit: 4 rounds, 90 minutes.
Do not paint any feature. Do not touch: LIST OF FROZEN PARTS.
Every round: checks/face_sheet.py with --before; name the three worst faults from the picture yourself.
Pass: lids, nostrils, lip line within 1 px of 720; tone.py |dL| < 2 in flat light; blink closes; same person at first sight.
Deliver: best/face_N, sheet.jpg, RESUME.md. Report under 100 words: state, faults worst first, not tried.
```

**Hair**
```
Make the HAIR of PERSON (stage 7). Face is frozen: best/face_N. Look: TARGET PICTURE OR VIDEO PICTURES.
Method: smooth sheets along the flow with a strand picture and soft alpha (reference/hair_parted), no narrow cards.
Read by eye: parting, hairline, way of the hair at 5 directions, hem heights. Limit: 4 rounds, 15,500 triangles, 1.5 MB picture.
Judge in Godot: front, 45, 90, back, run, shade, 90 px. Deliver best/hair_N, sheet, RESUME.md.
```

**Body**
```
Make the BODY and the GLB of PERSON (stages 8-10). Head frozen: best/face_N, best/hair_N. Height: METRES.
First decide carve or ruler from the body video and say why in one line. Clothes: LIST WITH COLOURS; no brand marks.
Limit: 3 rounds. Budget: SKILL.md stage 9. Pass: outline within 5 mm at 0/90/180; walk, run, scared, fall clean; load_test passes.
Deliver: GLB outside the game folder, glb_info output, sheet, RESUME.md. The leader copies it into the game.
```

**Game check (judge)**
```
Judge PERSON in the real town. You did not make it; do not read the maker's opinion. Change nothing.
Run run/people_film.py --people PERSON,ACCEPTED_PERSON --out DIR. Make small_view sheets (video crop first).
Look at every still at full size: sun, shade, night; 45, 90, 180 px; near front, 45, 90, blink.
Answer: same person as the video at first sight? yes/no. Then faults, worst first: place, light, size at which it shows, likely cause.
End with: ship, or mend (at most three things).
```

## Claude Code and Codex

| | Claude Code | OpenAI Codex |
|---|---|---|
| makers and judge | subagents, one at a time; judge = a fresh subagent that gets only pictures and the brief | if no subagents are at hand, run the parts in sequence with the same files; finish a part, write RESUME.md, start the next as if new |
| judge without a second agent | - | view only sheet and video, before reading RESUME.md; write the fault list to `verdict.md` first, then compare |
| long jobs | background task | same `run_locked.py`; poll its log file |
| finding this skill | AGENTS.md / CLAUDE.md line, or a copy or link under `.claude/skills/` | AGENTS.md line, or a copy or link under `.agents/skills/` |

Line for your repo's AGENTS.md (shown with this skill placed at `skills/turntable-person/`; change the path to where you put the folder):
`- 回転動画（体・顔）から人を作る・顔を直すとき：先に skills/turntable-person/SKILL.md と LESSONS.md を読む。進め方は同じフォルダの HARNESS.md。`

Handing over between the two: push RESUME.md, person.json and scripts on a branch; videos and models only where the owner has said so (private).
