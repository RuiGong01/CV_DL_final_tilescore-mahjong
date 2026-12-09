# Onboarding a new tile set

**Why this exists.** All of our training photos show one physical tile set (MJOD-2136). On tile designs the
models have never seen, end-to-end accuracy falls from 97 % to 74–76 % (`RESULTS.md`, external evaluation).
Most of the loss comes from the classifier, not the detector: RF-DETR still finds 90–95 % of tiles. So when a new
customer, club or table maker arrives with its own tiles, we adapt the **classifier** with a handful of labelled examples.
Task 2 showed that the classifiers learn from very few examples per class. This document turns that result into a
procedure.

## Overview

| Step | Who | Time | Tool |
|---|---|---|---|
| 1. Collect photos | customer or field operator | ~15 min | any phone |
| 2. Cut out and pre-sort tiles | script | ~1 min | `scripts/make_crops.py` |
| 3. Fix the labels (5 per tile) | operator | 15–30 min | any file manager |
| 4. Adapt the classifier | script | ~2 min GPU | `scripts/onboard_tile_set.py` |
| 5. Gate | script + operator | ~5 min | output of step 4 |
| 6. Shadow, release, monitor | ops | days | `MODEL_OPERATIONS.md` |

## 1. Collect photos

- About **20–30 photos** of the customer's set, face-up, roughly top-down, in the lighting where it will be used.
- Every one of the 34 tile types must appear at least 5 times across the photos. Spreading out a full set
  (136 tiles = 4 of each) over 6–8 photos covers this.
- Keep **5–10 extra photos aside** that are never used for training. They are the held-out test for step 5.
- Photos only. No annotation software is needed.

## 2. Cut out and pre-sort the tiles

```bash
uv run python scripts/make_crops.py --photos onboarding/clubA/photos --out onboarding/clubA/crops
uv run python scripts/make_crops.py --photos onboarding/clubA/heldout --out onboarding/clubA/heldout_crops
```

The detector finds the tiles (it transfers well to new sets). The current classifier sorts each crop into a
folder named after its tile code (`1m … 9m`, `1p … 9p`, `1s … 9s`, `1z … 7z`). File names end in the confidence,
for example `IMG_0042__007__0.31.jpg`, so the likely mistakes are easy to spot.

## 3. Fix the labels

Open the folders in any file manager:
- **Move** misfiled crops to the right folder. Check low-confidence files first.
- **Delete** non-tiles, tile backs, and tiles that aren't among the 34 (flowers and seasons).
- **5 correct crops per tile** are enough (170 total). Extra crops are fine; the script samples 5 per tile.
- Do the same for `heldout_crops/` but check **every** file there, because it is the ground truth for the gate.

Tile codes: `m` = characters (萬), `p` = circles/dots (筒), `s` = bamboo (索), `1z–4z` = East, South, West, North
winds, `5z` = white dragon, `6z` = green dragon, `7z` = red dragon. Red fives go into the normal 5 folders.

## 4. Adapt the classifier

```bash
uv run python scripts/onboard_tile_set.py --crops onboarding/clubA/crops --name clubA \
    --eval onboarding/clubA/heldout_crops
```

What the script does:
1. Starts from the deployed checkpoint (`models/dinov2_finetuned_full.pt`; `--classifier resnet50` also works).
2. Adds **replay**: the same number of crops from the original set (Task 2's 5-shot split), so the model learns the
   new tiles without forgetting the old ones. This needs `data/crops/` (SETUP.md section 5). Without it, the script trains
   on the new crops only and prints a warning.
3. Fine-tunes with Task 2's few-shot recipe: 400 AdamW steps, batch 32, label smoothing 0.1, cosine schedule,
   lower learning rate for the backbone than for the head.
4. Prints accuracy **before → after** on the held-out new-set crops and on the 1,694 original test crops.
5. Saves `models/dinov2_clubA.pt`. The record of how it was made (shots, seed, scores) is stored inside the checkpoint.

Cost: one run takes about 1.5–2 minutes and about 2 GB of GPU memory on an RTX 4070 Laptop. It runs on a CPU, but slowly
(tens of minutes). Run one adaptation at a time; the full multi-seed experiment (`adapt_fewshot.py`) is much heavier.

## 5. Gate (promote only if all pass)

| Gate | Threshold | Why |
|---|---|---|
| Held-out new-set crops | ≥ 95 % top-1 and higher than before | the point of onboarding |
| Original test crops | drop ≤ 1 point | no forgetting (replay is what makes this pass) |
| End-to-end on 5 held-out photos | every hand readable; the 4-copy check never fires | real use, not just crops |
| Low-confidence share on held-out photos | close to the 2 % baseline | the confidence alarm should stop firing |

Try the new model in the app before promoting it:

```bash
TILESCORE_DINOV2=models/dinov2_clubA.pt uv run streamlit run app.py
```

(`TILESCORE_RESNET50`, `TILESCORE_YOLO26N` and `TILESCORE_RFDETR_SMALL` override the other models the same way.
On PowerShell: `$env:TILESCORE_DINOV2="models/dinov2_clubA.pt"` first.)

If a gate fails: add 5 more crops per tile for the worst tiles (10-shot reached about 96 % in Task 2's study), check the
labels in step 3, and rerun. If the **detector** misses many tiles (more than 10 % in step 2), onboarding the
classifier won't be enough. That case needs labelled boxes and detector fine-tuning (`MODEL_OPERATIONS.md`, section 4).

## 6. Shadow, release, monitor

Follow `MODEL_OPERATIONS.md`: run the new model in shadow next to the current one for a few days of real use,
compare the low-confidence rates and any human corrections, then switch. Keep the previous checkpoint for one-step rollback.
Each customer gets its own checkpoint, named after the tile set. The base model stays unchanged.

## Evidence so far

| Experiment | Status | Result |
|---|---|---|
| Task 2 few-shot study (same tile set) | done (Task 2) | ~92 % top-1 with 5 crops per class, ~96 % with 10 |
| Out-of-the-box accuracy on unseen sets | done (`evaluate_external.py`) | 74–76 % end to end; 88.4 % (web photos) and 73.3 % (digital) single-tile, DINOv2 |
| 5-shot adaptation, web-photo tiles, seed 0 | **preliminary, one run** | ResNet-50 73.9 → 97.0 %, DINOv2 87.6 → 98.4 %; original test crops stayed at ≈ 97 % |
| Full experiment: 4 sets × 3 seeds + no-replay ablation | **not run** | `scripts/adapt_fewshot.py`. It needs a desktop or cloud GPU; it froze our laptop. |

Report the preliminary number as preliminary: one seed, one dataset, no confidence interval.

## Limits

- Tiles outside the 34 classes (flowers, seasons, jokers) need new classes, which means changing the output layer, not just onboarding.
- Very different photo conditions (overhead table camera, strong glare) may also need detector adaptation.
- The 5 labelled crops per tile must be correct. One mislabelled crop out of 5 is 20 % label noise for that tile.
