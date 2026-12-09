# Results: end-to-end system and external evaluation (Task 3, Minhao)

Connects the Task 1 detectors (YOLO26n, RF-DETR-S) with the Task 2 classifiers (ResNet-50, DINOv2).
The detection step finds the tiles in a photo, and the classification step names each one.

Folder map and setup: see `../README.md` and `../SETUP.md`. The pipeline is `core/pipeline.py`; the scripts below
are in `scripts/`; every number here comes from a CSV in `results/`.

## Results (214 test photos, 1,695 tiles; RTX 4070 Laptop)

Matching follows Task 1 exactly: score ≥ 0.25, greedy class-agnostic matching at IoU ≥ 0.5. Misses and false
alarms count as errors. Class-agnostic NMS is applied in every row (see below).

| Configuration | Tile acc. % | Macro-F1 % | Acc. on found tiles % | Photos 100 % right | Missed | False alarms | ms / photo (detect + classify) |
|---|---|---|---|---|---|---|---|
| **RF-DETR Small + DINOv2 ViT-S/14** | **97.05** | **96.73** | **97.80** | 82.2 | 13 | 24 | 58 + 81 = 140 |
| RF-DETR Small + ResNet-50 | 96.81 | 96.50 | 97.56 | 82.7 | 13 | 24 | 58 + 75 = 133 |
| YOLO26n + DINOv2 ViT-S/14 | 96.70 | 96.34 | 97.68 | 82.2 | 17 | 29 | 33 + 84 = 117 |
| YOLO26n + ResNet-50 | 96.46 | 96.08 | 97.44 | 82.7 | 17 | 29 | 33 + 79 = 112 |
| RF-DETR Small, own label | 95.34 | 94.93 | 96.08 | 80.4 | 13 | 24 | 58 |
| YOLO26n, own label | 94.04 | 93.33 | 94.99 | 80.4 | 17 | 29 | 33 |

**Findings**

1. **Task 1 reproduces.** Without the extra NMS, the detector-only rows give 94.04 % / 95.34 % tile accuracy and
   mAP50 94.93 / 96.65. Task 1 reported 94.04 / 95.28 and 94.93 / 96.68, so the pipeline and the class mapping are consistent.
2. **The two-stage design pays off.** All four detector + classifier combinations beat their detector alone, by
   +1.5 to +2.7 points of tile accuracy. The 95 % paired-bootstrap interval excludes 0 in every case
   (`results/classifier_gain_bootstrap.csv`). The classifier sees each tile at full resolution, while the
   detector sees the whole photo at 640 px. The largest single fix: RF-DETR labels 6p as 7p six times, and DINOv2
   never does (`figures/top_confusions.png`).
3. **Class-agnostic NMS is the cheapest win.** Per-class NMS keeps two boxes with different labels on the same
   tile. Removing them cuts false alarms from 143 → 29 (YOLO) and 164 → 24 (RF-DETR), and raises end-to-end
   macro-F1 by about 3 points, at no accuracy cost.
4. **Champion: RF-DETR + DINOv2** (97.05 %). **Challenger: YOLO26n + ResNet-50** (96.46 % at 112 ms, with a
   5 MB detector), the edge-deployment choice. The four combinations differ by under 0.6 points. That gap was not
   significance-tested, and Task 2 notes that gaps under about 1 point are within label noise. Choose by the deployment target instead.
5. Stage 2 adds about 75–85 ms per photo (crop + classify, about 8 tiles per photo on average). The share spent
   on cropping the 12-MP photos versus the network was not profiled.
6. What is left is mostly localization: 13–17 missed tiles and 24–29 false alarms. These are the same for every
   classifier, so further gains have to come from the detector.

## External (out-of-distribution) evaluation

**Why.** The official test split shares photo sessions and the single physical tile set with the training
data. A perceptual-hash check (16×16 dHash) shows the closest test/train pairs are consecutive shots of the
same tiles. So the 97 % above is *in-distribution* accuracy. `evaluate_external.py` tests the frozen models
on public data that was never used in training:

| Set | Source (license) | What | Used |
|---|---|---|---|
| Chinese (other set) | Roboflow `riichimahjongdetection/chinese-mahjong-detection` v4 (CC BY 4.0) | different Chinese tile set, 640-px photos | valid + test: 406 photos, 8,979 tiles (flowers ignored) |
| Japanese riichi | Roboflow `riichimahjongdetection/riichi-mahjong-detection` v3 (CC BY 4.0) | riichi tiles, red fives, blue mat | valid + test minus 7 duplicates of the Chinese set: 49 photos, 771 tiles (tile backs ignored, red fives → 5) |
| Web photos | github.com/Camerash/mahjong-dataset (MIT) | single tiles of many brands, scraped from the web | 541 tiles (bonus tiles dropped) |
| Digital | huggingface.co/datasets/pjura/mahjong_souls_tiles (Apache-2.0) | Mahjong Soul game tiles | 217 un-augmented test tiles |

Only the un-augmented valid/test splits of the Roboflow sets are used. The hash check found **no**
external photo close to any training photo. A third candidate, `hust-xq5rx/riichi-mahjong`, was dropped
because 126 of its 144 photos are near-copies of the Chinese set.

**Results** (RF-DETR boxes for the photo sets; tile accuracy %):

| Test set | Detector's own label | + ResNet-50 | + DINOv2 | Tiles found by RF-DETR / YOLO26n |
|---|---|---|---|---|
| MJOD test split (in-distribution) | 95.3 | 96.8 | **97.1** | 99.2 / 99.0 |
| Chinese, other set | 52.4 | 61.6 | **76.1** | 89.7 / 61.6 |
| Japanese riichi | 48.1 | 64.5 | **74.3** | 95.2 / 78.1 |
| Web photos, single tiles | 35.5 \* | 74.1 | **88.4** | n/a |
| Digital game tiles, single tiles | 22.1 \* | 60.8 | **73.3** | n/a |

\* RF-DETR run on the single-tile image; a tile it does not find counts as wrong (it found 73 % and 77 %).

**Findings**

1. **Accuracy drops sharply on unseen tile designs**, from 97 % to 74–76 % end to end with the best configuration.
   This is the honest generalization number for the report.
2. **The two-stage design and the DINOv2 choice matter far more out of distribution than in it.** In
   distribution, the classifier adds 1.5–2.7 points and ResNet-50 vs DINOv2 differ by 0.2. Out of distribution,
   DINOv2 adds **+24 to +26 points** over RF-DETR's own labels (95 % CI 21.6–31.0), and beats ResNet-50 by 10–15
   points on every set. Self-supervised pre-training (DINOv2) transfers better to new tile designs.
3. **RF-DETR localizes much better than YOLO26n on new data**: it finds 90–95 % of tiles, against 62–78 % for YOLO.
   Box precision stays above 90 % for both. In distribution the two detectors were within about 2 mAP points.
4. **Confidence is a usable drift signal.** The share of tiles where DINOv2 is less than 60 % confident rises from
   2 % (MJOD test) to 41 % (web photos) and 64 % (digital tiles). This supports the confidence alarm in
   `docs/MODEL_OPERATIONS.md`.
5. Typical new-design errors make sense visually. The white dragon is blank in these sets but a framed
   rectangle in ours (5z → 3m). Riichi 8s differs from the Chinese style (8s → 4z). Red fives are a new variant.

Files: `results/external/*.csv`, `figures/generalization_external.png`, `figures/example_external_riichi.png`.
Re-run: download the four sets as described in `SETUP.md` section 5, then `uv run python scripts/evaluate_external.py`.

## Onboarding a new tile set (preliminary)

One run of the adaptation experiment (web-photo tiles, Camerash, seed 0, 5 labelled crops per class plus replay
of original crops) raised top-1 from 73.9 → 97.0 % (ResNet-50) and 87.6 → 98.4 % (DINOv2). The 1,694 original test crops
stayed at ≈ 97 %. This is a single run, not yet repeated over seeds or the other sets. The full experiment is
`scripts/adapt_fewshot.py` (heavy; desktop or cloud GPU). Procedure: `docs/ONBOARDING_NEW_TILE_SET.md`.
