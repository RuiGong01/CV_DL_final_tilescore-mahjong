"""Few-shot adaptation to an unseen tile design (the maintenance loop in MODEL_OPERATIONS.md, tested).

Scenario: the deployed classifier meets a new tile set. An operator labels k = 5 crops per class (170 crops)
of the new design, and we fine-tune the *deployed* full-data checkpoint on them. The detector is unchanged.

For each external dataset and seed (0, 1, 2):
  adaptation pool   k crops per class of the new design
                      photo sets (rf_riichi, rf_chinese): taken from a random subset of photos; those photos
                      are removed from evaluation, so no evaluated photo contributes training crops
                      camerash: k random images per class; the rest is evaluated
                      mahjong_soul: k images per class from its *train* split; evaluated on its test split
  replay            + the same number of original MJOD crops (Task 2's 5-shot split for this seed), so
                    the model does not forget the original tile set
  recipe            Task 2's few-shot recipe: 400 AdamW steps, batch 32, label smoothing 0.1, weight decay
                    0.05, 20 warm-up steps then cosine decay; lr backbone/head = 1e-4/1e-3 (ResNet-50),
                    5e-5/1e-3 (DINOv2); training augmentation = mahjong_common.build_train_transform
Metrics: new-design accuracy before vs after (photo sets: full pipeline with RF-DETR boxes, same protocol as
evaluate_external.py; single-tile sets: top-1), and accuracy on the 1,694 MJOD test crops (forgetting check).
Ablation (seed 0 only): no replay.

Usage:  uv run python scripts/adapt_fewshot.py
"""
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tqdm import tqdm

import evaluate_external as ee
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))   # tilescore/ on the path -> `core` package
import core.pipeline as mp
from evaluate_end_to_end import CONF, match, score, _nms_idx
from core.pipeline import mc

ROOT = mp.ROOT
OUT = ROOT / "results" / "adaptation"
K, SEEDS, STEPS, BATCH = 5, (0, 1, 2), 400, 32
RECIPE = {"resnet50": {"backbone_lr": 1e-4, "head_lr": 1e-3, "head_prefix": "fc."},
          "dinov2": {"backbone_lr": 5e-5, "head_lr": 1e-3, "head_prefix": "1."}}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- data
class CropList(Dataset):
    def __init__(self, crops, labels, tf):
        self.crops, self.labels, self.tf = crops, labels, tf

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        return self.tf(self.crops[i]), self.labels[i]


def mjod_crops():
    meta = pd.read_csv(ROOT / "resources" / "crops_metadata.csv")
    splits = pd.read_csv(ROOT / "resources" / "kshot_splits.csv")
    load = lambda df: [Image.open(ROOT / "data" / "crops" / p).convert("RGB") for p in df.rel_path]
    test = meta[meta.split == "test"]
    replay = {s: meta[meta.crop_id.isin(mc.kshot_ids(splits, K, s))] for s in SEEDS}
    return (load(test), test.label.tolist()), {s: (load(d), d.label.tolist()) for s, d in replay.items()}


def photo_set(name):
    """Per photo: GT crops (for adaptation) and cached RF-DETR detections + crops (for evaluation)."""
    pipe = mp.Pipeline()
    photos = []
    for im in tqdm(ee.load_detection_set(name, ee.DETECTION_SETS[name]), desc=f"cache {name}"):
        img = mc.load_image(im["path"])
        gb_all = np.array([b for b, _ in im["gt"]], np.float32).reshape(-1, 4)
        gl_all = np.array([l for _, l in im["gt"]], int)
        keep_gt = gl_all != ee.IGNORE
        new_idx = -np.ones(len(gl_all), int); new_idx[keep_gt] = np.arange(keep_gt.sum())
        raw = mp.clip_boxes(pipe.detector("rfdetr_small")(img, conf=CONF), img.width, img.height)
        det = raw.filter(np.sort(_nms_idx(raw)))
        g_all = match(det.boxes, det.scores, gb_all)
        on_ignore = (g_all >= 0) & ~np.isin(g_all, np.where(keep_gt)[0])
        det = det.filter(~on_ignore)
        photos.append({
            "gt_crops": [mc.crop_tile(img, b) for b in gb_all[keep_gt]], "gt": gl_all[keep_gt],
            "det_crops": [mc.crop_tile(img, b) for b in det.boxes], "det_labels": det.labels,
            "g": np.array([new_idx[j] if j >= 0 else -1 for j in g_all[~on_ignore]], int)})
    return photos


def split_photos(photos, seed):
    """Add random photos to the adaptation pool until each class has >= K GT tiles (or 40 % of photos used),
    then sample K crops per class from the pool. Remaining photos are the evaluation set."""
    rng = random.Random(seed)
    order = list(range(len(photos))); rng.shuffle(order)
    pool, counts = [], np.zeros(mc.NUM_CLASSES, int)
    for i in order:
        if (counts >= K).all() or len(pool) >= 0.4 * len(photos):
            break
        pool.append(i); counts += np.bincount(photos[i]["gt"], minlength=mc.NUM_CLASSES)
    by_cls = {c: [] for c in range(mc.NUM_CLASSES)}
    for i in pool:
        for crop, y in zip(photos[i]["gt_crops"], photos[i]["gt"]):
            by_cls[int(y)].append(crop)
    crops, labels = [], []
    for c, lst in by_cls.items():
        for crop in rng.sample(lst, min(K, len(lst))):
            crops.append(crop); labels.append(c)
    return (crops, labels), [photos[i] for i in order if i not in set(pool)], len(pool)


def single_set(name, seed):
    items = [(p, y) for ds, p, y in ee.single_tile_items() if ds == name]
    rng = random.Random(seed)
    if name == "mahjong_soul":
        train = [(p, ee.map_soul(p.parent.name)) for p in sorted((ee.EXT / "mahjong_soul" / "dataset" / "train").glob("*/*.png"))]
        adapt_items, eval_items = [], items
        for c in range(mc.NUM_CLASSES):
            adapt_items += rng.sample([t for t in train if t[1] == c], K)
    else:
        adapt_items, eval_items = [], []
        for c in range(mc.NUM_CLASSES):
            cls = [t for t in items if t[1] == c]; rng.shuffle(cls)
            adapt_items += cls[:K]; eval_items += cls[K:]
    load = lambda its: ([mc.load_image(p) for p, _ in its], [y for _, y in its])
    return load(adapt_items), load(eval_items)


# ---------------------------------------------------------------- model
def fresh(name):
    return mp.load_classifier(name)   # deployed full-data checkpoint, on DEV


def finetune(model, name, crops, labels, seed):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    r = RECIPE[name]
    ds = CropList(crops, labels, mc.build_train_transform())
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=BATCH, sampler=RandomSampler(ds, replacement=True, num_samples=STEPS * BATCH, generator=g),
                    num_workers=6, drop_last=True, persistent_workers=False)
    groups = {}
    for n, p in model.named_parameters():
        p.requires_grad_(True)
        lr = r["head_lr"] if n.startswith(r["head_prefix"]) else r["backbone_lr"]
        groups.setdefault((lr, 0.05 if p.ndim > 1 else 0.0), []).append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()])
    base = [gr["lr"] for gr in opt.param_groups]
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    model.train()
    for step, (x, y) in enumerate(dl):
        f = (step + 1) / 20 if step < 20 else 0.5 * (1 + math.cos(math.pi * (step - 20) / (STEPS - 20)))
        for gr, b in zip(opt.param_groups, base):
            gr["lr"] = b * f
        x, y = x.to(DEV, non_blocking=True), y.to(DEV)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            loss = lossf(model(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    model.eval().requires_grad_(False)
    return model


def acc_crops(model, name, crops, labels):
    pred, _ = mp.classify(model, name, crops)
    return float((pred == np.asarray(labels)).mean())


def acc_pipeline(model, name, photos):
    per = []
    for ph in photos:
        pred = mp.classify(model, name, ph["det_crops"])[0] if model is not None else ph["det_labels"]
        per.append({"gt": ph["gt"], "pred": np.asarray(pred, int), "gt_of_pred": ph["g"]})
    return score(per)[0]["end_to_end_tile_accuracy"]


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (mj_test, mj_test_y), replay = mjod_crops()
    base_mjod = {n: acc_crops(fresh(n), n, mj_test, mj_test_y) for n in RECIPE}
    print("MJOD test crops, deployed models:", base_mjod)
    rows = []
    cache = {n: photo_set(n) for n in ee.DETECTION_SETS}
    for ds in ["rf_riichi", "rf_chinese", "camerash", "mahjong_soul"]:
        for seed in SEEDS:
            if ds in cache:
                (a_crops, a_y), ev_photos, n_pool = split_photos(cache[ds], seed)
                evaluate = lambda m, n: acc_pipeline(m, n, ev_photos)
                ev_info = f"{len(ev_photos)} held-out photos ({n_pool} photos used for adaptation)"
                own = acc_pipeline(None, None, ev_photos)
            else:
                (a_crops, a_y), (e_crops, e_y) = single_set(ds, seed)
                evaluate = lambda m, n: acc_crops(m, n, e_crops, e_y)
                ev_info = f"{len(e_y)} held-out tiles"
                own = np.nan
            for n in RECIPE:
                before = evaluate(fresh(n), n)
                variants = [("replay", True)] + ([("no_replay", False)] if seed == 0 else [])
                for vname, use_replay in variants:
                    crops = a_crops + (replay[seed][0] if use_replay else [])
                    ys = a_y + (replay[seed][1] if use_replay else [])
                    t0 = time.perf_counter()
                    m = finetune(fresh(n), n, crops, ys, seed)
                    secs = time.perf_counter() - t0
                    row = {"dataset": ds, "seed": seed, "classifier": n, "variant": vname,
                           "n_adapt_new": len(a_y), "n_replay": len(ys) - len(a_y), "eval_set": ev_info,
                           "detector_own_label": own, "acc_before": before, "acc_after": evaluate(m, n),
                           "mjod_before": base_mjod[n], "mjod_after": acc_crops(m, n, mj_test, mj_test_y),
                           "train_seconds": secs}
                    rows.append(row)
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                    del m; torch.cuda.empty_cache()
                    pd.DataFrame(rows).to_csv(OUT / "adaptation_runs.csv", index=False)
    df = pd.DataFrame(rows)
    summ = (df.groupby(["dataset", "classifier", "variant"])
              .agg(n_seeds=("seed", "nunique"), detector_own_label=("detector_own_label", "mean"),
                   acc_before=("acc_before", "mean"), acc_after=("acc_after", "mean"), acc_after_std=("acc_after", "std"),
                   mjod_before=("mjod_before", "mean"), mjod_after=("mjod_after", "mean"),
                   train_seconds=("train_seconds", "mean")).reset_index())
    summ["gain_pts"] = (summ.acc_after - summ.acc_before) * 100
    summ["mjod_change_pts"] = (summ.mjod_after - summ.mjod_before) * 100
    summ.to_csv(OUT / "adaptation_summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.precision", 3):
        print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
