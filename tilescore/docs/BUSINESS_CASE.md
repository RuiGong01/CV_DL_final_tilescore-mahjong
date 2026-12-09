# Business case: TileScore, an automatic mahjong scoring assistant

## The problem we solve

Mahjong is easy to play and hard to score. Under Japanese (riichi) rules a winning hand is worth points
according to its **yaku** (scoring patterns), **han** and **fu**. Hong Kong, Taiwanese and competition rules
each have their own tables. Many casual players can't score a hand without a cheat sheet or an experienced
player. In clubs and tournaments, scoring disputes slow tables down, and referees check hands by eye.

Tile recognition is the hard part of automating this. Once the 14 tiles are known, scoring is a solved,
rule-based problem: we use the open-source `mahjong` library. **TileScore** closes that gap. Point a camera at
the hand and get the tiles, the status (winning, ready or neither) and the score, in about 0.15 s on a laptop GPU.

## Product

**Input:** a photo of one player's hand (phone, webcam, or a camera above the table).
**Output:**
1. The 14 tiles, in reading order, each with a confidence value.
2. A **physical sanity check**. A set has only 4 copies of each tile, so 5 or more means a misread. This catches errors before they become wrong scores.
3. **Status and score**: winning hand → points, han/fu, yaku. Ready hand (tenpai) → the tiles it is waiting on. Otherwise → how many tiles from ready.
4. **Human-in-the-loop flags**: low-confidence tiles are drawn dashed. If set-aside tiles (for example flower tiles, which
   are not in the 34-tile model) make the hand scoreable, the app scores the confident tiles and says so.
5. **Full-set inventory**: counts out of 4 for every tile. This is the check an automatic table needs after shuffling.

## Who would use it

| Segment | Pain today | What TileScore gives them | Deployment form |
|---|---|---|---|
| **Casual and new players** | can't score without help; arguments at home games | scoring help on a phone; learn the yaku by seeing them | mobile app (on-device YOLO26n + ResNet-50) |
| **Clubs and parlors** | slow scoring, disputes, staff time | a camera per table, instant scoring, a log of every hand | table camera + local PC (RF-DETR + DINOv2) |
| **Tournaments and leagues** | referees verify hands by eye; results typed in by hand | independent verification and automatic result entry | referee tablet; flagged tiles go to a human |
| **Automatic table makers** | sensors detect tiles but can't name them; missing tiles after a shuffle go unnoticed | a vision module that names tiles and runs the 136-tile inventory check | embedded camera module, licensed per table |
| **Streaming and broadcast** | commentators score hands manually on air | live hand and score overlays | broadcast plug-in on the stream PC |
| **Accessibility** | low-vision players can't read the tiles easily | spoken tile names and scores | phone app with text-to-speech |

**Business models:** a freemium consumer app (free recognition, paid scoring rule packs and history); a per-table
subscription for clubs; licences for table makers; and a paid onboarding service for each new tile set (below).
We did not research market size or prices. Those would be the first step of a real go-to-market plan.

## Why our technical results support this

| Business requirement | Evidence (see `RESULTS.md`) |
|---|---|
| Correct enough to trust a score | 97.05 % per tile on the tile set we trained on. A 14-tile hand needs every tile right, so per-hand accuracy is lower (82 % of photos fully correct). That is why the sanity check and human flags are part of the product. |
| Fast enough for live play | 112–140 ms per photo on a laptop GPU, 0.7–3 s on a CPU |
| Works on cheap hardware | YOLO26n is a 5 MB detector. YOLO26n + ResNet-50 is within 0.6 points of the best pair. |
| Knows when it is unsure | Low-confidence share: 2 % on the familiar set, 41–64 % on unseen designs. The system flags exactly the tiles a person should check. |
| Tolerates new tile sets | Unseen tile designs: 74–76 % end to end, out of the box. This is the main risk, and onboarding addresses it. |
| Cheap to adapt to a customer's tiles | Preliminary single run: 5 labelled crops per tile (170 crops, about 2 min of GPU time) raise DINOv2 from 87.6 % to 98.4 % on a new style, with no loss on the original set |

## The scalability lever: onboarding a new tile set

Every club and every table maker uses its own tiles: different brands, colours, fonts and backs. Our external
evaluation shows that this is where accuracy drops (97 % → 74–76 %). So **onboarding a customer's tile set**
is part of the product, not an afterthought:

1. Photograph the customer's set (about 20 photos, all 34 tile types visible).
2. `make_crops.py` cuts the tiles out and pre-sorts them by the current model's guess. An operator only fixes the
   wrong ones: 5 per tile, about 15–30 minutes of work.
3. `onboard_tile_set.py` fine-tunes the classifier with replay of the original data (about 2 minutes on a GPU).
4. Accuracy gates on held-out photos of the new set and on the original test set, then shadow mode, then release.

This turns the generalization weakness into a repeatable, billable service measured in hours, not a new
research project. Details: [ONBOARDING_NEW_TILE_SET.md](ONBOARDING_NEW_TILE_SET.md).

## Risks and honest gaps

| Gap | Impact | Mitigation / roadmap |
|---|---|---|
| Trained on one physical tile set (MJOD-2136) | 74–76 % out of the box on new sets | onboarding (above); collect more sets over time |
| Scores the photo, not the game | the photo cannot show open melds, the winning tile, dora or the round state | the user sets the rules in the sidebar. A table-camera version would track discards and melds over time. |
| Riichi rules only | Hong Kong / Chinese Official / Taiwanese scoring not implemented | rule packs; the recognition part is rule-independent |
| No flower/season classes | flowers get flagged, not scored | add 8 classes. The Chinese external set has labelled flowers. |
| Per-hand accuracy below per-tile accuracy | one wrong tile can change the score | confidence flags + the 4-copy check + a one-tap correction UI (roadmap) |
| Adaptation evidence is one run | the 87.6 → 98.4 % figure is preliminary | run the full 3-seed × 4-set experiment (`adapt_fewshot.py`) on a desktop GPU |
| Prototype only | no mobile app, no API service yet | `MODEL_OPERATIONS.md` describes the production architecture; the Streamlit app is the demo |

## One-line pitch

> **TileScore turns any camera into a mahjong referee. It reads the hand, checks it is physically possible, and
> scores it in a fraction of a second. A new club's tiles can be onboarded in about an hour.**
