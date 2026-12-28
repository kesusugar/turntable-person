# EXAMPLES: measured numbers only

日本語：今日の実測値。絵・動画・モデルは入れていない。Machine: laptop, 4 cores, 16 GB, no use of a graphics card before Godot.

## GNM fit of one woman (15 pictures, 0 to -93 degrees, 1080 x 1440)

| | focal px | largest identity value | |
|---|---|---|---|
| GNM's own estimate | 1449-1453 | 10.4 | wrong head |
| our focal | 5850 | 4.2 | usable |
| our focal, identity prior .02 | 5850 | 2.6 | used |

| turn, degrees | cameras differ, rms px | landmarks, median px |
|---|---|---|
| 0 | 5.6 | 1.0 |
| -18 | 4.0 | 0.9 |
| -28 | 3.8 | 1.0 |
| -45 | 7.4 | 1.0 |
| -61 | 6.9 / 15.6 (two pictures) | 1.1 / 1.2 |
| -76 | 27.4 (this picture's own camera was off) | 1.2 |
| -93 | 11.5 | 1.4 |

Raw GNM against the video (px of 1080): jaw mean 5.4; profile mean 4.1; chin row 1; eye corners 9-18 short on each side. After an own head was fitted: jaw 2.0, profile 2.5, corners mostly 1.

## Time

| step | time |
|---|---|
| GNM step1: boxes 390 s, landmarks 215 s, first pose 55 s | 11-12 min |
| GNM step2, 2000 steps | the rest of about 18-25 min in all |
| align 75 s, measure 9 s, shape 60 s, skin 20-50 s, keys 20-30 s, reduce 12-28 s | about 4 min |
| cameras: frames 40 s, face_points 340 s (2 GB), others 30 s | 7 min |
| reading marks by eye | 15 min |
| body: garments, thin, bake, assemble, export, load test, pictures | 4-6 min a round |

## Finished game files

| | woman, long hair (this chain) | man 1, short hair | man 2, fringe |
|---|---|---|---|
| face / skin near | 12,599 + 5,886 | 25,573 (one part) | 25,837 (one part) |
| eyes, lashes, mouth | 2,984 | 782 | 2,969 |
| hair | 13,974 + 943 | 15,314 | 15,043 |
| clothes | 10,903 | 11,608 | 10,840 |
| far version | 7,169 | 8,657 | 8,708 |
| all, near + far | 54,458 | 61,934 | 63,397 |
| expressions / bones / clips | 14 / 67 / 6 | 14 | 14 |
| file, MB (1024 x 1024) | 5.4 | 4.8 | 4.8 |

## Eyes of man 2 before and after the owner's word

| | refused | accepted |
|---|---|---|
| opening, height x width mm | 10.0 x 27.9 (1 : 2.8) | 7.8 x 28.9 (1 : 3.7) |
| iris radius mm | 5.35 | 5.0 |
| L at the cheek's hollow / jaw side, evened against video | 76 / 68 | back to about 63 / 49 |

## Materials that passed in the town (woman)

| part | roughness | specular in Godot | transparency |
|---|---|---|---|
| face | picture, about .62, lips .38 | .35 | none |
| skin | .52 | .42 | none |
| eyes and lashes | .4 | .12 | depth pre-pass |
| hair cap | .74 | .06 | depth pre-pass |
| hair sheets | picture, .87 | .02 | depth pre-pass |
| clothes | picture | .20 | none |

Face gain, linear: .62 .56 .52. Night share of the street light: 2.6 x the older people's.
