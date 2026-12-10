# 🀄 TileScore: snap the tiles, get the score

TileScore reads a photo of mahjong tiles. It finds every tile, names it, and turns the hand into a game
decision: **is this a winning hand, and how many points is it worth?** It is the integrated system of our
CV & DL final project. It connects two detectors (Problem 1: tile localization) with two classifiers
(Problem 2: fine-grained tile recognition), then adds hand scoring, a demo app, evaluation scripts, and a
maintenance plan that includes adapting the system to a new tile set.

```
photo ─► detector (YOLO26n | RF-DETR-S) ─► class-agnostic NMS ─► crop each tile at full resolution
      ─► classifier (ResNet-50 | DINOv2 ViT-S/14) ─► tiles + confidence ─► hand ─► riichi / Chinese Official score
```

**New here? Start with [SETUP.md](SETUP.md)** (about 10 minutes, one command to install, one to run).

## What is in this folder

| Path | What |
|---|---|
| `app.py` | Streamlit app: score a hand (Japanese riichi or Chinese Official rules) from a sample photo, upload or webcam; visual model comparisons (two detectors, two classifiers, all six pipelines) |
| `serve.py` | FastAPI inference service: `POST /read` with a photo returns the hand, each tile's box, label and confidence, the score, timings and model versions (`GET /health` too) |
| `core/pipeline.py` | `Pipeline`: detect → NMS → crop → classify → hand string, plus the drawing helper |
| `core/chinese_scoring.py` | Chinese Official (Guobiao, 81 fan) scoring via the optional `PyMahjongGB` library |
| `core/hand_analysis.py` | Tile-count sanity check (max 4 copies per tile), winning or ready status, riichi score (open-source `mahjong` library) |
| `core/mahjong_common.py` | Team-shared crop, preprocessing and class-order code |
| `core/dinov2_classifier.py` | DINOv2 classifier definition and loader |
| `models/` | `class_map.json` and model info files; download the four trained models (≈ 300 MB) from the GitHub release |
| `scripts/evaluate_end_to_end.py` | All 6 configurations on the 214 test photos (Task 1 matching protocol, paired bootstrap) |
| `scripts/evaluate_external.py` | Out-of-distribution test on 4 public datasets never used in training |
| `scripts/make_figures.py` | Regenerates `figures/` from `results/` |
| `scripts/make_crops.py`, `scripts/onboard_tile_set.py` | Onboard a new tile set: cut and pre-sort crops, then 5-shot adapt the classifier |
| `scripts/adapt_fewshot.py` | Full few-shot adaptation experiment (3 seeds × 4 sets; **heavy**, see below) |
| `scripts/download_dataset.py` | Downloads the training/test photos (needs your own free Roboflow key) |
| `results/`, `figures/` | Every number and chart in the report and slides |
| `samples/` | Demo photos (credits in `samples/CREDITS.md`) |
| `data/` | Not stored in git; re-download the test data as described in `SETUP.md` section 5 and `data/DATA_SOURCES.md` |
| `resources/` | Crop metadata and the k-shot splits from Task 2 (used by the adaptation scripts) |
| `docs/RESULTS.md` | Full results and findings |
| `docs/BUSINESS_CASE.md` | Who would pay for this and why: the "scoring device" story |
| `docs/MODEL_OPERATIONS.md` | Deployment architecture, monitoring and maintenance plan |
| `docs/ONBOARDING_NEW_TILE_SET.md` | How a new customer's tile set is brought on board in about an hour |

## Headline results

| | Tile accuracy | Notes |
|---|---|---|
| **RF-DETR + DINOv2** (champion) | **97.05 %** in-distribution, 74–76 % on unseen tile sets | 140 ms / photo on an RTX 4070 Laptop |
| YOLO26n + ResNet-50 (edge option) | 96.46 % in-distribution | 112 ms / photo, 5 MB detector |
| Detector alone (no classifier) | 94.0–95.3 % in-distribution, 48–52 % on unseen sets | the baseline the two-stage design must beat |

- Adding the classifier helps in every combination: +1.5 to +2.7 points in-distribution, with 95 % bootstrap
  intervals that exclude 0. On unseen tile designs DINOv2 adds +24 to +26 points.
- Confidence is a working drift alarm. The share of low-confidence tiles rises from 2 % to 41–64 % on unseen designs.
- Preliminary onboarding result (one run, one seed): 5 labelled crops per tile raise DINOv2 from 87.6 % to
  98.4 % on a new tile style. Accuracy on the original set is unchanged.

Details: [docs/RESULTS.md](docs/RESULTS.md).

## Common commands (run inside this folder)

```bash
uv run streamlit run app.py                          # the app → http://localhost:8501
uv run uvicorn serve:app --port 8000                # the API: POST /read → http://localhost:8000/docs
uv run python scripts/evaluate_end_to_end.py         # needs data/, see SETUP.md
uv run python scripts/make_figures.py                # rebuild figures from results/
```

## Team

Khalil He · Minhao Zhang · Qixin Cui · Rui Gong · Vicky Chen

The original detection and classification notebooks are in the repository's `task1_eda_detection/`, `task2_C_resnet/`
and `task2_D_dinov2/` folders. This folder copies the shared modules, so it runs on its own.

Data: MJOD-2136 via Roboflow RF100-VL (training/test). External test sets are under CC BY 4.0, MIT and
Apache-2.0 licenses (see `docs/RESULTS.md`). Scoring: the [`mahjong`](https://github.com/MahjongRepository/mahjong) library (MIT).
