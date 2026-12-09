"""Task 3 end-to-end evaluation on the 214 official test images (1,695 GT tiles).

Configurations: {YOLO26n, RF-DETR-S} x {detector's own label, ResNet-50, DINOv2}, i.e. the four
detector+classifier combinations plus the two detector-only baselines from Task 1.

Matching protocol is identical to Task 1 (`Mahjong_EDA_Task1.ipynb`, section 5): keep detections with
score >= 0.25, greedily match them by descending score to unused GT boxes at IoU >= 0.5 (class-agnostic).
Because matching ignores the label, every config of one detector has the same matched boxes, so the
detector-only vs +classifier difference isolates the labelling step.

Each config is scored twice: with the detector's raw output (= Task 1 protocol, used to check that we
reproduce Task 1's numbers) and with class-agnostic NMS (the deployed pipeline setting).

Usage:  uv run python scripts/evaluate_end_to_end.py
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))   # tilescore/ on the path -> `core` package
import core.pipeline as mp
from core.pipeline import mc

ROOT = mp.ROOT
DATA = ROOT / "data" / "mahjong-vtacs-mexax-m4vyu-sjtd-2" / "test"
OUT = ROOT / "results"
CONF, IOU_MATCH = 0.25, 0.5
BG = 34
N_BOOT = 2000
COCO_ID_TO_TENHOU = {int(k): v for k, v in mp._CLASS_MAP["coco_category_id_to_label"].items()}
TENHOU_TO_COCO = {v: k for k, v in COCO_ID_TO_TENHOU.items()}


def iou_matrix(a, b):
    """a [N,4], b [M,4] xyxy -> [N,M] IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def match(pred_boxes, pred_scores, gt_boxes):
    """Task 1 greedy matching. Returns gt index (or -1) per prediction, predictions in input order."""
    out = -np.ones(len(pred_boxes), int)
    ious = iou_matrix(pred_boxes, gt_boxes)
    used = set()
    for i in np.argsort(-pred_scores, kind="stable"):
        best, bj = 0.0, None
        for j in range(len(gt_boxes)):
            if j not in used and ious[i, j] > best:
                best, bj = ious[i, j], j
        if bj is not None and best >= IOU_MATCH:
            used.add(bj); out[i] = bj
    return out


def f1_table(m, n=34):
    rows = []
    for c in range(n):
        tp = m[c, c]; fp = m[:, c].sum() - tp; fn = m[c, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"code": mc.TENHOU_CODES[c], "name": mc.NAMES_EN[c], "precision": p, "recall": r,
                     "f1": 2 * p * r / (p + r) if p + r else 0.0, "support": int(m[c, :].sum())})
    return pd.DataFrame(rows)


def score(per_image):
    """per_image: list of dicts with gt [G], pred [P], gt_of_pred [P]. Returns metrics + matrices."""
    cond = np.zeros((34, 34), int); e2e = np.zeros((35, 35), int)
    exact = 0; n_gt = 0
    for im in per_image:
        gt, pred, g = im["gt"], im["pred"], im["gt_of_pred"]
        n_gt += len(gt)
        hit = np.zeros(len(gt), bool); ok = True
        for p, j in zip(pred, g):
            if j >= 0:
                cond[gt[j], p] += 1; e2e[gt[j], p] += 1; hit[j] = True; ok &= gt[j] == p
            else:
                e2e[BG, p] += 1; ok = False
        for j in np.where(~hit)[0]:
            e2e[gt[j], BG] += 1; ok = False
        exact += ok
    return {
        "matched_boxes": int(cond.sum()),
        "conditional_accuracy": np.trace(cond) / cond.sum(),
        "conditional_macro_F1": f1_table(cond)["f1"].mean(),
        "end_to_end_tile_accuracy": np.trace(e2e) / n_gt,
        "end_to_end_macro_F1": f1_table(e2e)["f1"].mean(),
        "false_alarms": int(e2e[BG].sum()),
        "missed": int(e2e[:34, BG].sum()),
        "image_exact_rate": exact / len(per_image),
    }, cond, e2e


def correct_per_image(per_image):
    return np.array([sum(int(j >= 0 and im["gt"][j] == p) for p, j in zip(im["pred"], im["gt_of_pred"]))
                     for im in per_image]), np.array([len(im["gt"]) for im in per_image])


def coco_map(gt_json, preds):
    gt = COCO(); gt.dataset = gt_json; gt.createIndex()
    ev = COCOeval(gt, gt.loadRes(preds), "bbox"); ev.evaluate(); ev.accumulate(); ev.summarize()
    return ev.stats[0] * 100, ev.stats[1] * 100


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt_json = json.loads((DATA / "_annotations.coco.json").read_text())
    gt_json["categories"] = [c for c in gt_json["categories"] if c["id"] != 0]
    gt_json["annotations"] = [a for a in gt_json["annotations"] if a["category_id"] != 0]
    images = sorted(gt_json["images"], key=lambda i: i["id"])
    gts = defaultdict(list)
    for a in gt_json["annotations"]:
        x, y, w, h = a["bbox"]; gts[a["image_id"]].append(([x, y, x + w, y + h], COCO_ID_TO_TENHOU[a["category_id"]]))
    print(f"{len(images)} test images, {len(gt_json['annotations'])} GT tiles, device={mp.device_name()}")

    pipe = mp.Pipeline()
    dets, clss = list(mp.DETECTORS), ["resnet50", "dinov2"]
    for d in dets: pipe.detector(d)
    for c in clss: pipe.classifier(c)
    warm = mc.load_image(DATA / images[0]["file_name"])
    for d in dets:
        for c in ["none"] + clss:
            pipe.run(warm, d, c)

    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    rows_tile, coco_preds = [], {d: [] for d in dets}
    per = {(d, c, dd): [] for d in dets for c in ["none"] + clss for dd in (False, True)}
    timing = []
    for im in tqdm(images, desc="test images"):
        img = mc.load_image(DATA / im["file_name"])
        assert img.size == (im["width"], im["height"])
        gb = np.array([b for b, _ in gts[im["id"]]], np.float32).reshape(-1, 4)
        gl = np.array([l for _, l in gts[im["id"]]], int)
        for d in dets:
            # 1) low threshold, raw detector output -> COCO mAP (reproduces Task 1 detection metrics)
            low = mp.clip_boxes(pipe.detector(d)(img, conf=0.001), img.width, img.height)
            for b, s, l in zip(low.boxes, low.scores, low.labels):
                coco_preds[d].append({"image_id": im["id"], "category_id": TENHOU_TO_COCO[int(l)],
                                      "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                                      "score": float(s)})
            # 2) operating point conf 0.25, timed as deployed
            sync(); t0 = time.perf_counter()
            raw = mp.clip_boxes(pipe.detector(d)(img, conf=CONF), img.width, img.height)
            sync(); t_det = (time.perf_counter() - t0) * 1e3
            keep_dedup = np.isin(np.arange(len(raw)), _nms_idx(raw))
            labels = {"none": (raw.labels, raw.scores)}
            for c in clss:
                sync(); t0 = time.perf_counter()
                labels[c] = pipe.label(img, raw, c)
                sync(); t_cls = (time.perf_counter() - t0) * 1e3
                timing.append({"detector": d, "classifier": c, "detect_ms": t_det, "classify_ms": t_cls, "n_boxes": len(raw)})
            timing.append({"detector": d, "classifier": "none", "detect_ms": t_det, "classify_ms": 0.0, "n_boxes": len(raw)})
            for dd in (False, True):
                k = keep_dedup if dd else np.ones(len(raw), bool)
                g = match(raw.boxes[k], raw.scores[k], gb)
                for c in ["none"] + clss:
                    per[(d, c, dd)].append({"gt": gl, "pred": labels[c][0][k].astype(int), "gt_of_pred": g})
            g = match(raw.boxes[keep_dedup], raw.scores[keep_dedup], gb)
            for i, idx in enumerate(np.where(keep_dedup)[0]):
                rows_tile.append({"image": im["file_name"], "detector": d,
                                  "x0": raw.boxes[idx, 0], "y0": raw.boxes[idx, 1], "x1": raw.boxes[idx, 2], "y1": raw.boxes[idx, 3],
                                  "det_score": raw.scores[idx],
                                  "gt": mc.TENHOU_CODES[gl[g[i]]] if g[i] >= 0 else "background",
                                  **{f"pred_{c}": mc.TENHOU_CODES[int(labels[c][0][idx])] for c in ["none"] + clss},
                                  **{f"prob_{c}": float(labels[c][1][idx]) for c in clss}})

    # ---------------------------------------------------------------- aggregate
    tdf = pd.DataFrame(timing).groupby(["detector", "classifier"]).mean(numeric_only=True)
    maps = {d: coco_map(gt_json, coco_preds[d]) for d in dets}
    rows, boot = [], []
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(images), (N_BOOT, len(images)))
    for (d, c, dd), pi in per.items():
        m, cond, e2e = score(pi)
        t = tdf.loc[(d, c)]
        rows.append({"detector": d, "classifier": c, "agnostic_nms": dd,
                     "config": f"{mp.DETECTORS[d]} + {mp.CLASSIFIERS[c] if c != 'none' else 'own label'}",
                     **m, "detector_mAP50_95": maps[d][0], "detector_mAP50": maps[d][1],
                     "detect_ms": t.detect_ms, "classify_ms": t.classify_ms, "total_ms": t.detect_ms + t.classify_ms})
        if dd:
            tag = f"{d}__{c}"
            f1 = f1_table(e2e).merge(f1_table(cond)[["code", "f1"]], on="code", suffixes=("_end_to_end", "_conditional"))
            f1.to_csv(OUT / f"per_class_f1__{tag}.csv", index=False)
            labs = list(mc.TENHOU_CODES) + ["missed/bg"]
            pd.DataFrame(e2e, index=labs, columns=labs).to_csv(OUT / f"confusion_e2e__{tag}.csv")
            if c != "none":   # paired bootstrap over images: accuracy gain of classifier over detector's own label
                ca, n = correct_per_image(pi); cb, _ = correct_per_image(per[(d, "none", True)])
                diff = (ca[idx].sum(1) - cb[idx].sum(1)) / n[idx].sum(1)
                boot.append({"detector": d, "classifier": c, "gain_pts": (ca.sum() - cb.sum()) / n.sum() * 100,
                             "ci95_low": np.percentile(diff, 2.5) * 100, "ci95_high": np.percentile(diff, 97.5) * 100,
                             "p_gain_le_0": float((diff <= 0).mean())})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "end_to_end_summary.csv", index=False)
    pd.DataFrame(boot).to_csv(OUT / "classifier_gain_bootstrap.csv", index=False)
    pd.DataFrame(rows_tile).to_csv(OUT / "tile_predictions_test.csv", index=False)
    meta = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "conf": CONF, "iou_match": IOU_MATCH, "n_images": len(images),
            "n_gt": len(gt_json["annotations"]), "bootstrap_resamples": N_BOOT}
    (OUT / "run_info.json").write_text(json.dumps(meta, indent=2))

    show = ["config", "agnostic_nms", "end_to_end_tile_accuracy", "end_to_end_macro_F1", "conditional_accuracy",
            "image_exact_rate", "false_alarms", "missed", "total_ms"]
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(summary[show].sort_values(["agnostic_nms", "end_to_end_tile_accuracy"]).to_string(index=False))
        print(pd.DataFrame(boot).to_string(index=False))
        print("detector mAP50-95 / mAP50:", {d: tuple(round(x, 2) for x in v) for d, v in maps.items()})


def _nms_idx(det, iou=0.7):
    if len(det) == 0:
        return np.zeros(0, int)
    from torchvision.ops import nms
    return nms(torch.from_numpy(det.boxes), torch.from_numpy(det.scores), iou).numpy()


if __name__ == "__main__":
    main()
