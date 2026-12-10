# TileScore: Mahjong Tile Detection and Recognition

Final project for **Advanced Computer Vision with Deep Learning** (MS in Applied Data Science, University of Chicago, Autumn 2026). Group 3.

TileScore reads a photo of mahjong tiles. It finds every tile, names each one, and scores the hand. We split the
task into two computer vision problems and compared two models for each:

| Problem | Input → output | Models compared | Main metric |
|---|---|---|---|
| **1. Tile detection** | full photo → box and class for every tile | YOLO26n (CNN) vs RF-DETR Small (transformer) | mAP@50–95 |
| **2. Tile classification** | one cropped tile → 1 of 34 tile types | ResNet-50 (ImageNet) vs DINOv2 ViT-S/14 (self-supervised), full data and 1/5/10-shot | top-1, macro-F1 |

The two stages are then joined into one pipeline:

```
photo ─► detector (YOLO26n | RF-DETR) ─► class-agnostic NMS ─► crop each tile at full resolution
      ─► classifier (ResNet-50 | DINOv2) ─► tiles + confidence ─► hand ─► score
```

## Results

All numbers are on the official test split (214 photos, 1,695 tiles) unless noted.

| Model | Result |
|---|---|
| YOLO26n | mAP@50–95 69.8, mAP@50 94.9, 66.9 ms per photo (T4) |
| RF-DETR Small | mAP@50–95 72.1, mAP@50 96.7, 105.1 ms per photo (T4) |
| ResNet-50, fine-tuned | top-1 97.0%, macro-F1 97.0% (1,694 crops) |
| DINOv2 ViT-S/14, fine-tuned | top-1 97.3%, macro-F1 97.4% (1,694 crops) |
| **RF-DETR + DINOv2 (best system)** | **97.05% end-to-end tile accuracy**, 140 ms per photo (RTX 4070 Laptop) |
| YOLO26n + ResNet-50 (edge option) | 96.46% end-to-end tile accuracy, 112 ms per photo |

Findings:

- Adding a classifier after the detector improves every combination by **+1.5 to +2.7 points** (95% paired-bootstrap intervals exclude 0).
- With 10 labeled crops per tile type, both fine-tuned classifiers come within 1.5 points of training on all ~10,000 crops.
- **Generalization:** on four public sets with tile designs never seen in training, end-to-end accuracy drops to **74–76%**. DINOv2 adds 24–26 points over the detector's own labels and beats ResNet-50 by 10–15 points.
- Limitation: all training and test photos show one physical tile set, so 97% is in-distribution accuracy.

Full results: [`tilescore/docs/RESULTS.md`](tilescore/docs/RESULTS.md).

## Repository structure

```
.
├── README.md
├── task1_eda_detection/
│   ├── Mahjong_EDA_Task1.ipynb        # EDA + YOLO26n and RF-DETR training and evaluation
│   └── mahjong_core_results/          # EDA tables and figures, detection metrics, confusion matrices
├── task2_C_resnet/
│   ├── Task2_C_ResNet50.ipynb         # crop pipeline, ResNet-50 full-data and k-shot experiments
│   ├── mahjong_common.py              # shared crop, preprocessing and metric code
│   ├── class_map.json, kshot_splits.csv, crops_metadata.csv
│   └── results/, reports/, figures/
├── task2_D_dinov2/
│   ├── Task2_D_DINOv2.ipynb           # DINOv2 frozen probe, fine-tuning and few-shot experiments
│   ├── finetune_dinov2.py, run_experiments.py, dinov2_classifier.py, ...
│   └── results/, reports/, figures/
└── tilescore/                         # integrated system
    ├── app.py                         # Streamlit demo: photo → tiles → hand → score (riichi or Chinese Official rules)
    ├── serve.py                       # FastAPI inference service: POST /read, GET /health
    ├── core/                          # pipeline, hand analysis, shared modules
    ├── scripts/                       # end-to-end and external evaluation, figures, few-shot onboarding
    ├── docs/                          # results, model operations, business case, onboarding
    ├── results/, figures/, samples/
    ├── models/                        # weights are NOT in git; see "Quick start" below
    ├── pyproject.toml, uv.lock
    └── SETUP.md                       # step-by-step setup for Windows, macOS and Linux
```

## Quick start: run the demo

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the exact package versions from `uv.lock`.

```bash
git clone https://github.com/RuiGong01/CV_DL_final_tilescore-mahjong.git
cd CV_DL_final_tilescore-mahjong/tilescore
uv sync
```

Download the four model files from the [GitHub release](https://github.com/RuiGong01/CV_DL_final_tilescore-mahjong/releases/tag/v1.0) into `tilescore/models/`:

| File | Model | Size |
|---|---|---|
| `yolo26n_best.pt` | YOLO26n detector | 5 MB |
| `rfdetr_small_best.pth` | RF-DETR Small detector | 123 MB |
| `resnet50_full.pt` | ResNet-50 classifier | 90 MB |
| `dinov2_finetuned_full.pt` | DINOv2 ViT-S/14 classifier | 84 MB |

Then start the app:

```bash
uv run streamlit run app.py      # opens http://localhost:8501
uv run uvicorn serve:app --port 8000   # optional API: POST /read, docs at http://localhost:8000/docs
```

The first start needs internet once, to fetch the DINOv2 model code through Torch Hub. Each photo takes about
0.1–0.2 s on a GPU and 1–3 s on a CPU. Full instructions and troubleshooting: [`tilescore/SETUP.md`](tilescore/SETUP.md).

## Reproducing the results

The datasets are not stored in this repository. Re-download them first:

```bash
cd tilescore
ROBOFLOW_API_KEY=your_key uv run python scripts/download_dataset.py
```

A free Roboflow account provides the key. See `tilescore/SETUP.md` section 5 for the external test sets.

| Step | How |
|---|---|
| EDA and Problem 1 (detection) | run `task1_eda_detection/Mahjong_EDA_Task1.ipynb` (GPU recommended) |
| Problem 2 (classification) | run `task2_C_resnet/Task2_C_ResNet50.ipynb`, then `task2_D_dinov2/Task2_D_DINOv2.ipynb` |
| End-to-end system | `uv run python scripts/evaluate_end_to_end.py` |
| Unseen tile sets | `uv run python scripts/evaluate_external.py` |
| Figures | `uv run python scripts/make_figures.py` |

Every number in the report and slides comes from a CSV in `tilescore/results/` or the task folders' `results/`.

## Custom code

Two pieces had no existing library equivalent:

- **Two-stage evaluator** (`tilescore/scripts/evaluate_end_to_end.py`): matches detector boxes to ground truth at IoU ≥ 0.5, relabels each match with the classifier, and counts missed tiles and false alarms as errors. A paired bootstrap tests whether the classifier's gain is real.
- **Hand analysis** (`tilescore/core/hand_analysis.py`): turns recognized tiles into a hand string and checks it (at most 4 copies of any tile). It reports winning or ready status and scores the hand with the `mahjong` library.

The shared crop module (`task2_C_resnet/mahjong_common.py`) gives both classifiers identical crops, splits and metrics.

## Data

| Dataset | Use | License |
|---|---|---|
| [MJOD-2136](https://github.com/jaheel/MJOD-2136), via Roboflow RF100-VL "mahjong" v2 | training, validation, test (2,135 photos, 15,037 tiles, 34 classes) | see source |
| Roboflow "Chinese Mahjong Detection" v4 | external test only | CC BY 4.0 |
| Roboflow "Riichi Mahjong Detection" v3 | external test only | CC BY 4.0 |
| [Camerash/mahjong-dataset](https://github.com/Camerash/mahjong-dataset) | external test only | MIT |
| [pjura/mahjong_souls_tiles](https://huggingface.co/datasets/pjura/mahjong_souls_tiles) | external test only | Apache-2.0 |

No external set was used for training. Sample photo credits: [`tilescore/samples/CREDITS.md`](tilescore/samples/CREDITS.md).

## Team

Khalil He · Minhao Zhang · Qixin Cui · Rui Gong · Vicky Chen

## References

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR.
- Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision. TMLR. arXiv:2304.07193.
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. ICLR.
- Carion, N., et al. (2020). End-to-end object detection with transformers. ECCV.
- Roboflow (2025). RF-DETR. https://github.com/roboflow/rf-detr
- Ultralytics (2025). YOLO26. https://docs.ultralytics.com
- MahjongRepository. mahjong (Python scoring library). https://github.com/MahjongRepository/mahjong

## License

No open-source license has been chosen yet; please contact the authors before reusing the code. Datasets and pretrained weights keep their own licenses listed above.
