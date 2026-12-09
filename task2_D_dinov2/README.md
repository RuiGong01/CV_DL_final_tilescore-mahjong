# Task 2 DINOv2 handoff

This folder contains Ray’s 34-class single-tile classifier and official-test comparison. It runs beside Vicky’s `task2_C_resnet` folder. All four compared methods use the same official single-tile crops, the same 34-entry Tenhou order, and the same few-shot manifests.

## Results for Vicky

All results use the same 1,694 official test crops. Values are percentages. The few-shot columns show the mean across three paired draws. The full-data condition uses one fit.

| Classifier | 1-shot Top-1 | 5-shot Top-1 | 10-shot Top-1 | Full Top-1 | Full Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Frozen ResNet-50 + logistic regression | 15.2 | 37.6 | 47.1 | 77.1 | 76.1 |
| Fine-tuned ResNet-50 | 48.1 | 92.3 | 95.5 | 97.0 | 97.0 |
| Frozen DINOv2 + logistic regression | 24.8 | 49.7 | 60.6 | 81.3 | 80.7 |
| Fine-tuned DINOv2 | 37.7 | 92.0 | 96.2 | 97.3 | 97.4 |

Both fine-tuned models used 400 updates and a batch size of 32 for each few-shot run, with the same training crops for each seed. Relative to the original DINOv2 runs, Top-1 rose by 5.47, 14.66, and 9.62 percentage points at 1, 5, and 10 shots. The DINOv2 minus ResNet-50 Top-1 differences were −10.35, −0.35, and +0.71 points. The full-data models used their original schedules and scored 97.34% (DINOv2) and 96.99% (ResNet-50). These results use ground-truth box crops from the official test split. The external tile-set evaluation awaits the reviewed self-collected data.

- `results/task2_comparison_summary.csv` has both metrics, sample SD, and the number of runs.
- `results/dinov2_fewshot_budget_comparison.csv` pairs the original DINOv2, matched DINOv2, and Vicky’s ResNet-50 results by budget and seed.
- `results/dinov2_finetuned_fewshot_matched_runs.csv` and `results/dinov2_finetuned_fewshot_matched_test_predictions.csv` contain nine matched DINOv2 runs and 15,246 predictions.
- `results/dinov2_runs.csv` and `results/dinov2_finetuned_runs.csv` report ten runs each. The corresponding prediction CSVs contain 16,940 predictions and confidences each.
- `results/class_counts.csv`, the confusion matrices, and the per-class CSVs support EDA and error analysis.
- `figures/` contains the comparison figure, confusion matrices, and reviewed crop examples. `reports/error_review.md` records the visual observations.

## Fine-tuned DINOv2 inference

The full-data checkpoint contains all 12 trained ViT blocks and the 34-class head. A fresh process reproduced all 1,694 test predictions, and both detector paths returned a tile code per box on the same official 23-tile photo. Use the same crop preparation shown below with the shared PyTorch classifier interface.

```python
from dinov2_classifier import load_dinov2_finetuned, mc

model = load_dinov2_finetuned("models/dinov2_finetuned_full.pt")
indices, probabilities = mc.classify_crops(model, crops, batch_size=32, amp=False)
codes = [mc.TENHOU_CODES[index] for index in indices]
```

Use `--finetuned` in `integration_example.py` to select this checkpoint. The training recipe and dependency versions are in `models/dinov2_finetuned_info.json`. The first load requires the pinned encoder code through Torch Hub.

## Frozen DINOv2 inference

From this folder, import the adapter. Use the same upright RGB image for detection and cropping, and pass detector boxes as original-image pixel coordinates `[x0, y0, x1, y1]`.

```python
from pathlib import Path
from dinov2_classifier import classify_dinov2_crops, load_dinov2, mc

model = load_dinov2(Path("models") / "dinov2_full.joblib")
image = mc.load_image("photo.jpg")
# detector_boxes is the N x 4 array on this upright image.
crops = [mc.crop_tile(image, box) for box in detector_boxes]
indices, probabilities = classify_dinov2_crops(model, crops)
assert probabilities.shape == (len(crops), 34)
codes = [mc.TENHOU_CODES[index] for index in indices]
hand_string = mc.to_hand_string(codes)
```

The `joblib` file stores the scaler, linear head, and input contract. The first load downloads the pinned public backbone through Torch Hub and reuses its cache thereafter. Match scikit-learn 1.8.0 and joblib 1.5.3 for the delivered bundle. The version manifest is `models/dinov2_full.json`.

A new process reproduced all 1,694 full-data predictions from the original crop pixels. For one official 23-tile photo, both existing Task 1 checkpoints yielded 23 boxes at score threshold 0.25, and the DINOv2 adapter returned 23 ordered tile codes for each. The JSON records preserve the actual boxes, tile codes, and confidence values. This is an interface check on one photo. The separate Task 3 benchmark should evaluate the full pipeline across the chosen test split. [Official test image mirror](https://huggingface.co/datasets/probicheaux/rf100-vl/viewer/default/test)

To repeat a detector integration check, install the corresponding detector package and run the example from this directory against a photo of your choice.

```bash
python integration_example.py --detector yolo \
  --weights '../task 1 & eda/Yolo 26n-best.pt' --photo /path/to/photo.jpg \
  --output results/yolo_dinov2_integration.json
python integration_example.py --detector rfdetr \
  --weights '../task 1 & eda/rfdetr best.pth' --photo /path/to/photo.jpg \
  --output results/rfdetr_dinov2_integration.json
```

### External test

Once the team has a reviewed self-collected COCO export, use stage 5 of Vicky’s notebook to create `selfshot_crops.zip` and `selfshot_crops_metadata.csv`. Then run `python evaluate_external.py /path/to/selfshot_artifacts`. The script loads the saved full-data classifiers, scores the same external crops, and writes separate coverage, metric, and error CSVs. The external files are held out from fitting.

## Reproduce the experiments

Keep both Task 2 folders under the same project directory. In Colab, put them under the project folder on Drive and select a GPU runtime before opening `Task2_D_DINOv2.ipynb`. The notebook runs a small real-crop forward pass, fits ten frozen probes, runs the original ten and the matched nine full-backbone fine-tuning fits, creates the plots, and reloads both full-data models for verification. By default, reproduction writes into a separate `colab_run` or `notebook_run` directory. Train and test feature caches are keyed to crop IDs, the archive contents, backbone revision, preprocessing, runtime, and precision.

The DINOv2 runs used an Apple M2 Pro GPU with PyTorch MPS and FP32. The original DINOv2 few-shot protocol used 140 updates and batch size 24. The matched protocol used 400 updates and batch size 32 while retaining the DINOv2 learning rates and augmentation. Full-data fine-tuning used five epochs for DINOv2 and 12 epochs for ResNet-50, both with batch size 64. A separate Jupyter kernel replayed the matched checkpoints and regenerated the same comparison CSVs. The notebook supports CUDA in Colab, and the model can be loaded on CUDA, MPS, or CPU. The model manifests record the software versions and training configurations.

The comparison uses Vicky’s data and ResNet-50 evaluation. The public components are [RF100-VL Mahjong v2](https://universe.roboflow.com/rf100-vl/mahjong-vtacs-mexax-m4vyu-sjtd/dataset/2), the [pinned Meta DINOv2 code and weights](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8), and [scikit-learn logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html). OpenAI Codex (GPT-6) assisted with implementation and verification.
