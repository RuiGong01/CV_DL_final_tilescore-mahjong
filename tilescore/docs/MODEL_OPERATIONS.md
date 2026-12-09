# Model Operations: Deployment Architecture and Maintenance Plan

*Task 3 (Minhao). Covers report section 4, "Model Operations" (10 pts).*

## 1. Use case

An **automatic mahjong table / scoring assistant**. A camera above the table, or a phone, photographs the
tiles. The system returns every tile's position and identity plus the hand in Tenhou notation (`123m456p789s11z`),
and a scoring engine (for example the open-source `mahjong` Python library) consumes that string. The same
service also powers the Streamlit demo in this folder.

## 2. Deployment architecture

```
 ┌──────────────┐  JPEG   ┌────────────────────────── Inference service (one GPU container) ───────────────────────────┐
 │ Table camera │ ──────▶ │ FastAPI / Streamlit                                                                       │
 │ Phone / web  │  HTTPS  │   1. decode + EXIF upright, cap at 4608 px                                                │
 └──────────────┘         │   2. Detector  (RF-DETR-S  or YOLO26n @ 640 px)  → boxes, scores, detector labels         │
        ▲                 │   3. class-agnostic NMS (IoU 0.7)                                                         │
        │ JSON            │   4. crop_tile on full-res photo (+10 % pad)  → batch of 224 px crops                     │
        │ hand + boxes    │   5. Classifier (DINOv2-S/14 fine-tuned  or ResNet-50) → label + softmax prob             │
        └──────────────── │   6. reading order, hand string, low-confidence flags                                     │
                          └──────────┬──────────────────────────────────────────────┬──────────────────────────────────┘
                                     │ every request: image hash, boxes,            │ models pulled at start-up
                                     │ labels, probs, latency, model versions       │ (pinned version tags)
                                     ▼                                              │
                          ┌──────────────────────┐   human review UI   ┌────────────┴────────────┐
                          │ Prediction log +      │ ─────────────────▶ │ Model registry           │
                          │ image store (S3/GCS)  │  (low-conf tiles)  │ (MLflow / W&B / HF Hub)  │
                          └──────────┬───────────┘                     └────────────▲────────────┘
                                     │ labelled corrections                         │ promote if gates pass
                                     ▼                                              │
                          ┌──────────────────────────────────────────────────────────┴──┐
                          │ Retraining pipeline (scheduled / triggered): data merge →   │
                          │ fine-tune → evaluate_end_to_end.py on frozen test set →     │
                          │ shadow run → canary → promote                               │
                          └─────────────────────────────────────────────────────────────┘
```

**Packaging.** One Docker image built from this repo's `pyproject.toml` and `uv.lock`. The base image is
`nvidia/cuda:12.8-runtime`, and torch is the `cu128` wheel. `uv sync --frozen` reproduces the exact environment
used for the reported numbers. Weights are not baked into the image. They are pulled from the model registry
by version tag at start-up, so a model update needs no rebuild.

**Serving options** (same code, different front ends):

| Target | Configuration | Why |
|---|---|---|
| Cloud GPU (T4 / L4) | RF-DETR-S + DINOv2, FastAPI behind a load balancer, autoscale on queue length | best accuracy; GPU memory ≈ 1 GB, so several replicas fit on one GPU |
| Edge device in the table (Jetson Orin / laptop GPU) | YOLO26n + ResNet-50, exported to ONNX → TensorRT FP16 | YOLO26n is 5 MB and the fastest detector; ResNet-50 runs well in TensorRT |
| CPU-only kiosk | YOLO26n + ResNet-50 (ONNX Runtime) | no GPU needed; a few seconds per photo is fine for a scoring assistant |

**Interface.** `POST /read` with an image returns
`{hand, tiles:[{code, name, box, prob, det_score}], timings_ms, model_versions}`. The Streamlit app is the
human-facing client of the same `Pipeline` class (`mahjong_pipeline.py`).

**Safety rails at inference.** If a tile's classifier probability is below 0.6, it is flagged for confirmation.
In the demo it is drawn dashed, and the table UI would ask the player. A thin outline marks tiles where the
detector and the classifier disagree. When the number of tiles is implausible for the game state (for example,
not 13 or 14 for a hand), the system asks for a retake instead of scoring.

**Measured performance** (RTX 4070 Laptop, 214 test photos): RF-DETR + DINOv2 reaches 97.05 % end-to-end tile
accuracy at 140 ms per photo, and YOLO26n + ResNet-50 reaches 96.46 % at 112 ms. Peak GPU memory for all four
models loaded together is under 1 GB. Details: `README.md`, `results/end_to_end_summary.csv`.

## 3. Monitoring

Logged per request: model version tags, number of tiles, the distribution of confidences, the
detector–classifier disagreement rate, latency (p50 / p95), and image brightness and size.

| Signal | Alert when | Likely cause |
|---|---|---|
| Mean classifier confidence (rolling 1 day) | drops > 5 pts below the test-set baseline | new tile brand, new lighting or camera (data drift) |
| Detector–classifier disagreement rate | > 2× test-set rate | one of the two models is drifting |
| Share of flagged tiles | > 10 % | as above; also triggers collection of those images |
| User corrections ("this tile is wrong") | any systematic pair, e.g. 2s→3s | a class-specific weakness, shown in a confusion dashboard |
| p95 latency | > 2× baseline | hardware or concurrency issue (an ops problem, not model drift) |

**Evidence that the confidence signal works.** On unseen public datasets (`README.md`, "External evaluation"),
the share of tiles below 60 % DINOv2 confidence rises from 2 % on our test split to 41 % on web photos of other
brands and 64 % on digital tiles. End-to-end accuracy on new tile designs falls from 97 % to 74–76 %. So a
confidence alarm would fire exactly when the model needs adapting.

The test-set baseline for each signal comes from `results/end_to_end_summary.csv` and
`results/tile_predictions_test.csv`, which are produced by `evaluate_end_to_end.py`.

## 4. Maintenance and parameter-update process

1. **Collect.** Low-confidence and user-corrected tiles are stored with their crops and boxes. The biggest known
   risk is **domain shift to other tile brands**. The training data comes from one tile set, as the team
   noted in the 11/20 meeting. The plan is to photograph 2–3 more brands and add them as a separate
   "brand B" evaluation set.
2. **Label.** Reviewers confirm or correct the flagged tiles in a simple review UI (Label Studio or Roboflow).
   Because the classifier works on single crops, labelling means picking 1 of 34 classes per tile, which
   is much cheaper than drawing boxes.
3. **Retrain (cheapest first).**
   - *Classifier only* (most common case). On unseen tile sets the detector still finds 90–95 % of tiles
     (RF-DETR); most of the lost accuracy is in labelling, so retraining the classifier fixes the larger part. Task 2 showed that DINOv2 / ResNet-50 reach ~92 % top-1 with only
     **5 labelled crops per class** and ~96 % with 10. So adapting to a new brand needs ≈ 170–340 labelled
     crops, and fine-tuning takes minutes. The detector is unchanged. The step-by-step procedure, tools
     (`scripts/make_crops.py`, `scripts/onboard_tile_set.py`) and promotion gates are in
     [ONBOARDING_NEW_TILE_SET.md](ONBOARDING_NEW_TILE_SET.md). A preliminary single run raised DINOv2 from 87.6 % to
     98.4 % on web-photo tiles with 5 crops per class, while original-set accuracy held at ≈ 97 %.
   - *Detector.* Retrain only when localisation degrades, i.e. more misses or false alarms on the new data.
     Fine-tune from the current checkpoint on the old and new images combined, to avoid forgetting.
   - Hyper-parameters (learning rates, epochs, label smoothing, crop padding) stay fixed and are versioned
     in each checkpoint's `*_info.json`. Changing them is a deliberate experiment, not part of routine retraining.
4. **Evaluate (gates).** `evaluate_end_to_end.py` runs on (a) the frozen official test split and (b) the
   accumulated new-domain set. A candidate is promoted only if:
   - end-to-end tile accuracy on the official test set does not drop by more than 0.5 pts (no regression),
   - accuracy on the new-domain set improves, and no class's F1 drops by more than 3 pts,
   - p95 latency stays within 10 % of the current model's.
5. **Release.** The candidate first runs in **shadow mode**: it scores live traffic, but its outputs are only logged
   and compared. Next comes a **canary** on 10 % of tables for a few days, then promotion in the registry. The
   previous version stays tagged, so rollback is a one-line config change.
6. **Cadence.** Monthly review of the drift dashboard, with retraining triggered by the alerts above. A full
   re-evaluation also runs whenever dependencies (torch / ultralytics / rfdetr) are upgraded, because the
   `uv.lock` pin is what makes the numbers reproducible.

## 5. Reproducing the reported system

```bash
uv sync                                                    # environment (CUDA 12.8 wheels)
# run inside tilescore/ (full instructions: SETUP.md)
ROBOFLOW_API_KEY=... uv run python scripts/download_dataset.py
uv run python scripts/evaluate_end_to_end.py       # results/*.csv
uv run python scripts/evaluate_external.py         # results/external/*.csv (needs data/external, SETUP.md)
uv run python scripts/make_figures.py              # figures/*.png
uv run streamlit run app.py                        # demo
```
