# Task 2 (C) outputs: guide for D (DINOv2) and E (end-to-end pipeline / demo)

Shared code: mahjong_common 1.0.0. All files are in `/content/drive/MyDrive/2026Winter_CV_DL_Final/task2_C_resnet`.
To use this path in your own Colab, add a shortcut to the shared folder in your My Drive (right-click the folder -> Organize -> Add shortcut -> My Drive).
If you use an AI coding assistant, give it this README together with `mahjong_common.py`, so that it calls these functions instead of re-implementing them.
Full write-up of the ResNet-50 part: [Task 2 (Person C) Report: ResNet-50 Tile Classification](https://docs.google.com/document/d/1UnVqSor-kcJCGyrjzcKmfFi8eyVmLNUvBMZLotbNiP4/edit).

## Files
| File | Contents |
|---|---|
| `mahjong_common.py` | Shared code: class order, cropping, preprocessing, model loading and inference, metrics. **Import it; do not re-implement it.** |
| `crops.zip` | All single-tile crops (train 10440, valid 2902, test 1694 crops), laid out as `crops/{train,valid,test}/{00_1m ... 33_7z}/<crop_id>.jpg` |
| `crops_metadata.csv` | One row per crop: crop_id, split, label (0-33), code, rel_path, source image, box and crop coordinates on the source image |
| `kshot_splits.csv` | Few-shot splits: seeds [0, 1, 2]; within each class the crops are ranked 0-9; k-shot = rank < k (nested: 1-shot inside 5-shot inside 10-shot) |
| `class_map.json` | Class order, English names, original dataset class names, COCO category_id -> label |
| `models/resnet50_full.pt` | ResNet-50 trained on all training crops: test top-1 = 0.9699, macro-F1 = 0.9702 |
| `results/` | Results table `task2_resnet_results.csv` and per-crop test predictions |
| `figures/`, `reports/` | Figures and the text summary of each stage |

## Conventions all three of us must share
1. **Class order** = `mc.TENHOU_CODES`: 1m-9m (characters), 1p-9p (circles), 1s-9s (bamboo), 1z-7z (East, South, West, North, White, Green, Red). Output index i of every classifier is the i-th entry of this list. E plugs the ResNet-50 and the DINOv2 classifiers into the same pipeline, so the order must be identical.
2. **Cropping**: on the original image (rotated upright by its EXIF tag), expand the box (x0, y0, x1, y1) on each side by 0.1 x box width/height, then downscale so that the longer side is at most 512 px -> `mc.crop_tile(img, box)`.
3. **Preprocessing**: resize keeping the aspect ratio to 224x224, pad with the ImageNet mean color, then ImageNet normalization -> `mc.build_eval_transform()`. DINOv2 can use exactly the same preprocessing (224 = 16 x 14).
4. **Test set** = `meta[meta.split == 'test']` (1694 crops); **metrics** = `mc.compute_metrics(y_true, y_pred)` (top-1 and macro-F1).
5. **Training sets**: few-shot `mc.kshot_ids(splits, k, seed)` with k in [1, 5, 10] and seed in [0, 1, 2] (9 runs), plus one run on all training crops (k = all). Train only on these crops and do not use the validation set for model selection (the ResNet runs do not).

## D: DINOv2 experiments
To make the DINOv2 results directly comparable with the ResNet-50 ones:
- On frozen DINOv2 features, use the same classifier as the frozen ResNet-50 baseline: `make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))` from scikit-learn. Frozen ResNet-50 and frozen DINOv2 then differ only in the backbone. kNN or other heads can be reported in addition.
- Run k = 1, 5, 10 with seeds 0, 1, 2, plus one run on all training crops.
- Save results as a CSV with columns `model,k,seed,n_train,top1,macro_f1` (k is 1, 5, 10 or all; model name e.g. `dinov2_frozen_lr`), so that they can be merged with `results/task2_resnet_results.csv` into one plot.

ResNet-50 test top-1 for reference (few-shot values are means over 3 seeds), at 1 / 5 / 10 / all crops per class: fine-tuned 48.1 / 92.4 / 95.5 / 97.0%; frozen features + logistic regression 15.2 / 37.6 / 47.2 / 77.1%. The test set contains some labeling errors, so about 97% is close to the ceiling, and differences under about 1 point at k = 10 or with all data are not meaningful.

Loading the data:
```python
import sys
from pathlib import Path
C_DIR = Path('/content/drive/MyDrive/2026Winter_CV_DL_Final/task2_C_resnet')
sys.path.insert(0, str(C_DIR))
import mahjong_common as mc, pandas as pd
crops_root = mc.ensure_crops(C_DIR / 'crops.zip', '/content')   # unzips to /content/crops (slow only the first time)
meta = pd.read_csv(C_DIR / 'crops_metadata.csv')
splits = pd.read_csv(C_DIR / 'kshot_splits.csv')
train, test = meta[meta.split == 'train'], meta[meta.split == 'test']
sub = train[train.crop_id.isin(mc.kshot_ids(splits, k=5, seed=0))]   # the same 5-shot crops the ResNet used
ds = mc.CropDataset(sub, crops_root, mc.build_eval_transform())      # items are (tensor[3,224,224], label)
```

## E: using the classifier
```python
import mahjong_common as mc
clf = mc.load_classifier(C_DIR / 'models' / 'resnet50_full.pt')   # uses the GPU if available, otherwise the CPU
img = mc.load_image('photo.jpg')       # rotated upright by EXIF; give this SAME img to the detector
boxes = ...                             # detector output: pixel coordinates on img, [[x0, y0, x1, y1], ...]
crops = [mc.crop_tile(img, b) for b in boxes]
pred, probs = mc.classify_crops(clf, crops)   # pred[i] is in 0-33
codes = [mc.TENHOU_CODES[i] for i in pred]
hand = mc.to_hand_string(codes)               # e.g. '123m456p789s11z', ready for the mahjong library
```
Ultralytics `results[0].boxes.xyxy` and RF-DETR `detections.xyxy` are pixel coordinates on the input image, so as long as the detector and `crop_tile` receive the same `img`, the coordinates match. On a T4, classifying a 14-tile hand takes about 68 ms including preprocessing.
