"""Out-of-distribution evaluation on public mahjong datasets that were NOT used for training.

Training data = MJOD-2136 (one physical Chinese tile set, 12-MP phone photos). External sets:

Single-tile classification (image = one tile):
  camerash      github.com/Camerash/mahjong-dataset (MIT): web-scraped photos of many brands; 8 bonus classes dropped
  mahjong_soul  huggingface.co/datasets/pjura/mahjong_souls_tiles (Apache-2.0): digital tiles from the game
                Mahjong Soul; un-augmented test images only
Full-pipeline detection (photo = many tiles), valid + test splits only (no Roboflow augmentation copies):
  rf_riichi       Roboflow riichimahjongdetection/riichi-mahjong-detection v3 (CC BY 4.0): Japanese riichi tiles,
                  red fives -> 5m/5p/5s, tile backs (0z) = ignore
  (rf_hust_riichi, Roboflow hust-xq5rx/riichi-mahjong v8, was dropped: 126/144 of its valid+test photos are
   near-duplicates of rf_chinese photos, so it is not independent evidence.)
  rf_chinese      Roboflow riichimahjongdetection/chinese-mahjong-detection v4 (CC BY 4.0): Chinese tiles,
                  flowers/seasons (1f-8f) = ignore
De-duplication: rf_riichi photos that are near-duplicates (16x16 dHash, Hamming <= 10) of an rf_chinese photo are
removed from rf_riichi, so every photo is counted once. None of the external photos is a near-duplicate of MJOD.
All Roboflow images are 640x640 (stretched or letterboxed by the uploader), i.e. much lower resolution than MJOD.

Ignore boxes: a prediction matched (IoU >= 0.5) to an ignore box is dropped (not a false alarm), and ignore boxes
are not counted as misses. Otherwise the protocol equals evaluate_end_to_end.py / Task 1.

Usage:  uv run python scripts/evaluate_external.py
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))   # tilescore/ on the path -> `core` package
import core.pipeline as mp
from evaluate_end_to_end import BG, CONF, N_BOOT, correct_per_image, f1_table, match, score, _nms_idx
from core.pipeline import mc

EXT = mp.ROOT / "data" / "external"
OUT = mp.ROOT / "results" / "external"
IGNORE = -1
C = mc.CODE_TO_IDX
CLASSIFIERS = ["resnet50", "dinov2"]
CONFIGS = ["none"] + CLASSIFIERS


# ---------------------------------------------------------------- label mapping -> Tenhou index (or IGNORE / None)
def map_camerash(name):
    suit, val = name.split("-", 1)
    if suit == "bonus":
        return None
    if suit in ("dots", "bamboo", "characters"):
        return C[val + {"dots": "p", "bamboo": "s", "characters": "m"}[suit]]
    return C[{"east": "1z", "south": "2z", "west": "3z", "north": "4z", "white": "5z", "green": "6z", "red": "7z"}[val]]


def map_soul(folder):
    if folder[1] in "bnp":
        return C[folder[0] + {"b": "s", "n": "m", "p": "p"}[folder[1]]]
    return C[{"ew": "1z", "sw": "2z", "ww": "3z", "nw": "4z", "wd": "5z", "gd": "6z", "rd": "7z"}[folder]]


def map_tenhou_like(name):
    """rf_riichi / rf_chinese names: 1m..9s, 1z..7z (Tenhou honor order, checked visually), 0x = red five,
    0z = tile back, Nf = flower/season."""
    if name.endswith("f") or name == "0z":
        return IGNORE
    if name[0] == "0":
        return C["5" + name[1]]
    return C[name]


def map_hust(name):
    m = re.fullmatch(r"(\d)(man|pin|sou)", name)
    if m:
        return C[m[1] + {"man": "m", "pin": "p", "sou": "s"}[m[2]]]
    return C[{"east": "1z", "south": "2z", "west": "3z", "north": "4z", "haku": "5z", "hatsu": "6z", "chun": "7z"}[name]]


DETECTION_SETS = {"rf_riichi": map_tenhou_like, "rf_chinese": map_tenhou_like}
DEDUP_AGAINST = {"rf_riichi": "rf_chinese"}


def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((17, 16), Image.BILINEAR), np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


def split_files(name):
    return sorted(p for s in ("valid", "test") for p in (EXT / name / s).glob("*.jpg"))


def duplicates_of(name, other, max_dist=10):
    h = np.stack([dhash(p) for p in split_files(name)])
    o = np.stack([dhash(p) for p in split_files(other)])
    d = np.unpackbits(h[:, None] ^ o[None], axis=2).sum(2).min(1)
    return {p.name for p, di in zip(split_files(name), d) if di <= max_dist}
SET_INFO = {
    "camerash": "web photos, many brands (single tiles)",
    "mahjong_soul": "digital game tiles (single tiles)",
    "rf_riichi": "Japanese riichi tiles, 640 px photos",
    "rf_chinese": "Chinese tiles, 640 px photos",
}


# ---------------------------------------------------------------- single-tile sets
def single_tile_items():
    items = []
    for r in csv.DictReader(open(EXT / "camerash" / "data.csv")):
        y = map_camerash(r["label-name"])
        if y is not None:
            items.append(("camerash", EXT / "camerash" / "images" / r["image-name"], y))
    for p in sorted((EXT / "mahjong_soul" / "dataset" / "test").glob("*/*.png")):
        if "_aug_" not in p.name:
            items.append(("mahjong_soul", p, map_soul(p.parent.name)))
    return items


def eval_single(pipe):
    rows = []
    items = single_tile_items()
    for ds, path, y in tqdm(items, desc="single-tile sets"):
        img = mc.load_image(path)
        row = {"dataset": ds, "file": path.name, "gt": mc.TENHOU_CODES[y]}
        for c in CLASSIFIERS:   # classifier on the given tile image (it is already a crop)
            pred, prob = mp.classify(pipe.classifier(c), c, [img])
            row[f"pred_{c}"], row[f"prob_{c}"] = mc.TENHOU_CODES[int(pred[0])], float(prob[0].max())
        for d in mp.DETECTORS:  # detector on the tile image: top-scoring box's own label (or nothing)
            det = pipe.detect(img, d, conf=CONF)
            row[f"found_{d}"] = len(det) > 0
            row[f"pred_{d}"] = mc.TENHOU_CODES[int(det.labels[det.scores.argmax()])] if len(det) else "none"
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "single_tile_predictions.csv", index=False)
    summ = []
    for ds, g in df.groupby("dataset"):
        for m in CLASSIFIERS + list(mp.DETECTORS):
            yt = g["gt"].map(C).values
            yp = g[f"pred_{m}"].map(lambda s: C.get(s, -1)).values
            met = mc.compute_metrics(yt, yp)
            summ.append({"dataset": ds, "description": SET_INFO[ds], "n_tiles": len(g), "model": m,
                         "kind": "classifier on crop" if m in CLASSIFIERS else "detector's own label",
                         "top1": met["top1"], "macro_f1": met["macro_f1"],
                         "tile_found_rate": g[f"found_{m}"].mean() if m in mp.DETECTORS else 1.0})
    return pd.DataFrame(summ)


# ---------------------------------------------------------------- detection sets
def load_detection_set(name, mapper):
    drop = duplicates_of(name, DEDUP_AGAINST[name]) if name in DEDUP_AGAINST else set()
    if drop:
        print(f"{name}: removing {len(drop)} photos that duplicate {DEDUP_AGAINST[name]}")
    images = []
    for split in ("valid", "test"):
        j = json.loads((EXT / name / split / "_annotations.coco.json").read_text())
        cmap = {c["id"]: c["name"] for c in j["categories"]}
        gts = defaultdict(list)
        for a in j["annotations"]:
            nm = cmap[a["category_id"]]
            if nm in ("mahjong", "chinese-mahjong", "mahjong-tiles"):   # Roboflow supercategory placeholder
                continue
            x, y, w, h = a["bbox"]
            gts[a["image_id"]].append(([x, y, x + w, y + h], mapper(nm)))
        for im in j["images"]:
            if im["file_name"] in drop:
                continue
            images.append({"path": EXT / name / split / im["file_name"], "gt": gts[im["id"]]})
    return images


def eval_detection(pipe, name, mapper):
    images = load_detection_set(name, mapper)
    per = {(d, c): [] for d in mp.DETECTORS for c in CONFIGS}
    loc = {d: {"tp": 0, "fp": 0, "fn": 0} for d in mp.DETECTORS}
    rows = []
    for im in tqdm(images, desc=name):
        img = mc.load_image(im["path"])
        gb_all = np.array([b for b, _ in im["gt"]], np.float32).reshape(-1, 4)
        gl_all = np.array([l for _, l in im["gt"]], int)
        keep_gt = gl_all != IGNORE
        new_idx = -np.ones(len(gl_all), int); new_idx[keep_gt] = np.arange(keep_gt.sum())
        for d in mp.DETECTORS:
            raw = mp.clip_boxes(pipe.detector(d)(img, conf=CONF), img.width, img.height)
            det = raw.filter(np.sort(_nms_idx(raw)))          # deployed setting: class-agnostic NMS
            g_all = match(det.boxes, det.scores, gb_all)
            on_ignore = (g_all >= 0) & ~np.isin(g_all, np.where(keep_gt)[0])
            det = det.filter(~on_ignore)
            g = np.array([new_idx[j] if j >= 0 else -1 for j in g_all[~on_ignore]], int)
            loc[d]["tp"] += int((g >= 0).sum()); loc[d]["fp"] += int((g < 0).sum())
            loc[d]["fn"] += int(keep_gt.sum() - (g >= 0).sum())
            labels = {"none": det.labels}
            for c in CLASSIFIERS:
                labels[c] = pipe.label(img, det, c)[0]
            for c in CONFIGS:
                per[(d, c)].append({"gt": gl_all[keep_gt], "pred": np.asarray(labels[c], int), "gt_of_pred": g})
            for i in range(len(det)):
                rows.append({"dataset": name, "image": im["path"].name, "detector": d,
                             "x0": det.boxes[i, 0], "y0": det.boxes[i, 1], "x1": det.boxes[i, 2], "y1": det.boxes[i, 3],
                             "det_score": det.scores[i],
                             "gt": mc.TENHOU_CODES[gl_all[keep_gt][g[i]]] if g[i] >= 0 else "background",
                             **{f"pred_{c}": mc.TENHOU_CODES[int(labels[c][i])] for c in CONFIGS}})
    summ, boot = [], []
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(images), (N_BOOT, len(images)))
    n_gt = sum(int((np.array([l for _, l in im["gt"]]) != IGNORE).sum()) for im in images)
    for (d, c), pi in per.items():
        m, cond, e2e = score(pi)
        L = loc[d]
        summ.append({"dataset": name, "description": SET_INFO[name], "n_images": len(images), "n_tiles": n_gt,
                     "detector": d, "classifier": c,
                     "config": f"{mp.DETECTORS[d]} + {mp.CLASSIFIERS[c] if c != 'none' else 'own label'}",
                     "tile_recall_loc": L["tp"] / max(L["tp"] + L["fn"], 1),
                     "box_precision_loc": L["tp"] / max(L["tp"] + L["fp"], 1), **m})
        if c != "none":
            ca, n = correct_per_image(pi); cb, _ = correct_per_image(per[(d, "none")])
            diff = (ca[idx].sum(1) - cb[idx].sum(1)) / np.maximum(n[idx].sum(1), 1)
            boot.append({"dataset": name, "detector": d, "classifier": c, "gain_pts": (ca.sum() - cb.sum()) / n.sum() * 100,
                         "ci95_low": np.percentile(diff, 2.5) * 100, "ci95_high": np.percentile(diff, 97.5) * 100})
    return pd.DataFrame(summ), pd.DataFrame(boot), pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = mp.Pipeline()
    single = eval_single(pipe)
    single.to_csv(OUT / "single_tile_summary.csv", index=False)
    S, B, R = [], [], []
    for name, mapper in DETECTION_SETS.items():
        s, b, r = eval_detection(pipe, name, mapper)
        S.append(s); B.append(b); R.append(r)
    det = pd.concat(S); det.to_csv(OUT / "detection_summary.csv", index=False)
    pd.concat(B).to_csv(OUT / "classifier_gain_bootstrap.csv", index=False)
    pd.concat(R).to_csv(OUT / "tile_predictions.csv", index=False)
    with pd.option_context("display.width", 220, "display.precision", 3, "display.max_columns", 30):
        print(single[["dataset", "n_tiles", "model", "top1", "macro_f1", "tile_found_rate"]].to_string(index=False))
        print(det[["dataset", "n_images", "n_tiles", "config", "tile_recall_loc", "box_precision_loc",
                   "conditional_accuracy", "end_to_end_tile_accuracy", "end_to_end_macro_F1", "image_exact_rate"]].to_string(index=False))
        print(pd.concat(B).to_string(index=False))


if __name__ == "__main__":
    main()
