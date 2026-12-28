# START: the brief to paste

日本語：どのリポジトリでも、Claude Code / Codex にこの文を貼れば始められる頼み方。カッコ内を埋めて使う。

下の文をそのまま貼り、（　）の中を埋める。成果物の置き場所は自分のプロジェクトに合わせて 1 行目で指定する。

```text
このリポジトリで、回転動画 2 本からゲーム用の人物を 1 人作ってください。
手順書は（このスキルのフォルダのパス。例：skills/turntable-person/）にあります。
最初に SKILL.md、LESSONS.md、HARNESS.md を全部読むこと。
このスキルのフォルダは読むだけ。成果物は（成果物の置き場所。例：characters/NAME/ や
新しいブランチの docs/characters/NAME/）に入れてください。

人物：（名前と役。例：会社員の女性、20代後半）
身長：（例：1.60 m）
動画：添付の 1 本目が全身、2 本目が顔

決まり
- 動画の人物・服・髪の色に合わせる。大人だけ。実在のロゴは入れない。
- 顔は GNM Head を動画に合わせ、正面の写真をそのまま貼る。目鼻口を描き足さない。
- 完成形は次の構成：GLB（エンジン共通形式）、遠距離用の軽い形（_low）、骨、
  動作 6 種、表情 14 種、まばたき。
  近距離 48,000〜55,000 三角形、遠距離 8,700 以下、ファイル 5.6 MB 以下。
- 動画、写真、GNM の重みは GitHub（公開・非公開を問わず共有リポジトリ）に入れない。
- （任意）使うプロジェクトが Godot の場合は、integration/GODOT.md の連携
  （ポストインポート、夜フィル、まばたき、キャラ登録、撮影）まで行うこと。
  他エンジンなら、同等の連携をそのエンジンの流儀で行うこと。

手順書の後で分かった注意
- 街の日陰では肌と濃い髪がかなり暗く映る。日陰でも確かめ、日なたで白く飛ばない
  範囲で明るくする。
- 髪の内側の板を黒くしない。前髪を板や櫛の歯の形にしない。生え際に黒い塊を
  残さない。
- 服に小さな白い点や穴がないか、目だけでなく数えて確かめる。
- 作る前に、頭身、脚の長さ、腰の位置を動画と比べる。

最後に、動画とモデルを並べた画像（正面・斜め・横・後ろ、顔と全身）も一緒に入れ、
残っている粗を悪い順に正直に書いてください。
```

## Notes for the owner

- The skill itself is HARNESS-driven: one maker per part, round limits, a
  judge who did not make it. If you run several agents, give each part its own
  brief from HARNESS.md instead of one long order.
- The output location line is the only project-specific part. In the project
  this skill came from it was a new branch `codex/portrait-N` with the files
  under `docs/characters/portrait-N/`; a plain folder in your project works
  just as well. What matters: the skill folder stays read-only, and the
  finished GLB, its `_low` version and the comparison sheet land together.
- The numbers in the brief (triangles, file size, 6 motions, 14 expressions)
  are the proven budget of the original project. If your engine or scene
  differs, change the numbers in the brief — and in SKILL.md stage 9 — before
  the first round, not during it.
- The required deliverable is engine-neutral: the two GLBs, the comparison
  sheet and the flaw list. The Godot line in the brief is an optional add-on
  for Godot projects only — drop it, or swap in your engine's equivalent,
  when yours is not Godot.
