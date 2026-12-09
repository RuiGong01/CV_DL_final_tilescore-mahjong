# mahjong_common.py -- shared code for Task 2 (owner: C = Vicky). Unmodified copy in TileScore core/.
# D (DINOv2) and E (end-to-end pipeline / demo) should import this file directly instead of
# re-implementing cropping, preprocessing or the class order; otherwise model inputs will not match training.
"""
- TENHOU_CODES / NAMES_EN            : fixed order of the 34 classes (= classifier output index)
- parse_tile_name / build_class_map  : dataset class names -> fixed class order
- load_image / load_image_for_annotations / crop_tile / letterbox / crop_annotations
- build_train_transform / build_eval_transform / CropDataset
- build_resnet50 / save_classifier / load_classifier / classify_crops / classify_boxes
- compute_metrics / make_kshot_splits / kshot_ids / ensure_crops / to_hand_string
"""
__version__ = "1.0.0"

import math
import os
import random
import re
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T

# ---------------------------------------------------------------- constants (D/E: do not change)
PAD_RATIO = 0.10   # crop = box expanded on every side by 10% of the box width / height
IMG_SIZE = 224     # model input is 224x224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FILL_RGB = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)  # padding color, ~0 after normalization

TENHOU_CODES = ([f"{n}m" for n in range(1, 10)] + [f"{n}p" for n in range(1, 10)]
                + [f"{n}s" for n in range(1, 10)] + [f"{n}z" for n in range(1, 8)])
NUM_CLASSES = len(TENHOU_CODES)  # 34
CODE_TO_IDX = {c: i for i, c in enumerate(TENHOU_CODES)}
NAMES_EN = ([f"Character {n}" for n in range(1, 10)] + [f"Circle {n}" for n in range(1, 10)]
            + [f"Bamboo {n}" for n in range(1, 10)]
            + ["East Wind", "South Wind", "West Wind", "North Wind",
               "White Dragon", "Green Dragon", "Red Dragon"])


def class_dir(idx):
    """Crop sub-folder name, e.g. 00_1m. The numeric prefix makes alphabetical order equal to the class
    index, so torchvision's ImageFolder reads the classes in the same order."""
    idx = int(idx)
    return f"{idx:02d}_{TENHOU_CODES[idx]}"


# ---------------------------------------------------------------- class-name parsing
_SUIT_WORDS = {
    "m": ["character", "characters", "char", "chars", "crack", "cracks", "crak", "craks",
          "man", "manzu", "wan", "wanzi"],
    "p": ["circle", "circles", "dot", "dots", "pin", "pins", "pinzu", "tong", "tongzi",
          "coin", "coins", "ball", "balls", "wheel", "wheels", "bing"],
    "s": ["bamboo", "bamboos", "bam", "bams", "sou", "souzu", "so", "tiao", "tiaozi", "stick", "sticks"],
}
_HONOR_WORDS = {
    "1z": ["east", "east wind", "wind east", "ton", "dong"],
    "2z": ["south", "south wind", "wind south", "nan"],
    "3z": ["west", "west wind", "wind west", "sha", "xi"],
    "4z": ["north", "north wind", "wind north", "pei", "bei"],
    "5z": ["white", "white dragon", "dragon white", "haku", "bai", "blank"],
    "6z": ["green", "green dragon", "dragon green", "hatsu", "fa"],
    "7z": ["red", "red dragon", "dragon red", "chun", "zhong"],
}
_EN_NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
           "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def parse_tile_name(name):
    """Convert a class name written in many styles to a tenhou code
    (1m..9m characters, 1p..9p circles, 1s..9s bamboo, 1z..7z East South West North White Green Red).
    Returns None if not recognized. E.g. 'Bamboo 1'->'1s', 'character_9'->'9m', 'Red'->'7z', '1B'->'1s'."""
    s = str(name).strip().lower()
    s = re.sub(r"[\s_\-./,]+", " ", s).strip()
    for w, d in _EN_NUM.items():
        s = re.sub(rf"\b{w}\b", d, s)
    m = re.fullmatch(r"([1-9]) ?([mps])", s)              # tenhou style: 1m 5p 9s
    if m:
        return m.group(1) + m.group(2)
    m = re.fullmatch(r"([1-7]) ?z", s)                    # 1z..7z
    if m:
        return m.group(1) + "z"
    for code, words in _HONOR_WORDS.items():              # honors
        if s in words:
            return code
    for suit, words in _SUIT_WORDS.items():               # 'bamboo 1' / '1 bamboo' / 'bamboo1'
        for w in words:
            w = re.escape(w)
            m = re.fullmatch(rf"{w} ?([1-9])", s) or re.fullmatch(rf"([1-9]) ?{w}", s)
            if m:
                return m.group(1) + suit
    m = re.fullmatch(r"([1-9]) ?([bcd])", s) or re.fullmatch(r"([bcd]) ?([1-9])", s)  # 1B / 1C / 1D style
    if m:
        num = m.group(1) if m.group(1).isdigit() else m.group(2)
        letter = m.group(2) if m.group(1).isdigit() else m.group(1)
        return num + {"b": "s", "c": "m", "d": "p"}[letter]
    return None


def build_class_map(id2name, overrides=None, require_all=True):
    """id2name: {COCO category_id: class name}. Returns {COCO category_id: project class index 0-33}.
    The mapping must be one-to-one (with require_all=True all 34 tiles must appear), otherwise an error
    explains what is wrong. overrides: {class name: tenhou code} for names that are not recognized."""
    overrides = {str(k).strip(): v for k, v in (overrides or {}).items()}
    mapping, problems = {}, []
    for cid, name in id2name.items():
        code = overrides.get(str(name).strip()) or parse_tile_name(name)
        if code not in CODE_TO_IDX:
            problems.append(f"unrecognized class name: {name!r}")
            continue
        mapping[int(cid)] = CODE_TO_IDX[code]
    seen = {}
    for cid, idx in mapping.items():
        seen.setdefault(idx, []).append(id2name[cid])
    dups = {TENHOU_CODES[i]: names for i, names in seen.items() if len(names) > 1}
    if dups:
        problems.append(f"several class names map to the same tile: {dups}")
    if require_all:
        missing = [TENHOU_CODES[i] for i in range(NUM_CLASSES) if i not in seen]
        if missing:
            problems.append(f"no class name maps to these tiles: {missing}")
    if problems:
        raise ValueError("Could not map the dataset class names to the 34 tiles "
                         "(see the category list printed above):\n  " + "\n  ".join(problems))
    return mapping


# ---------------------------------------------------------------- image loading / cropping / padding
EXIF_ORIENTATION = 0x0112


def exif_orientation(img):
    try:
        return int(img.getexif().get(EXIF_ORIENTATION, 1) or 1)
    except Exception:
        return 1


def load_image(path):
    """Read a photo and rotate it upright according to its EXIF tag (needed for phone photos; same behavior
    as Ultralytics/OpenCV). E: pass this same img to the detector and to crop_tile so coordinates match."""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def load_image_for_annotations(path, expected_w, expected_h, ambiguous="transpose"):
    """Read a dataset image so that its pixel orientation matches the width/height stored in the COCO
    annotations. Returns (RGB image, how it was loaded)."""
    expected = (int(expected_w), int(expected_h))
    with Image.open(path) as im:
        orient = exif_orientation(im)
        if orient == 1:
            return im.convert("RGB"), "raw"
        raw_size = im.size
        tim = ImageOps.exif_transpose(im)
        if tim.size == expected and raw_size != expected:
            return tim.convert("RGB"), "exif_transposed"
        if raw_size == expected and tim.size != expected:
            return im.convert("RGB"), "raw_exif_ignored"
        if ambiguous == "transpose":       # e.g. 180-degree rotation: same width/height, size cannot tell
            return tim.convert("RGB"), "ambiguous_transposed"
        return im.convert("RGB"), "ambiguous_raw"


def crop_box_coords(box_xyxy, img_w, img_h, pad=PAD_RATIO):
    """Expand box (x0, y0, x1, y1) on each side by pad x box width/height, clip it to the image and
    return integer pixel coordinates."""
    x0, y0, x1, y1 = (float(v) for v in box_xyxy)
    bw, bh = x1 - x0, y1 - y0
    X0 = int(math.floor(max(0.0, x0 - pad * bw)))
    Y0 = int(math.floor(max(0.0, y0 - pad * bh)))
    X1 = int(math.ceil(min(float(img_w), x1 + pad * bw)))
    Y1 = int(math.ceil(min(float(img_h), y1 + pad * bh)))
    return X0, Y0, max(X1, X0 + 1), max(Y1, Y0 + 1)


MAX_CROP_SIDE = 512  # crops are downscaled so the longer side is at most 512 px (never upscaled)


def limit_size(img, max_side=MAX_CROP_SIDE):
    """Downscale (never upscale) so the longer side is at most max_side, keeping the aspect ratio."""
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    s = max_side / max(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def crop_tile(img, box_xyxy, pad=PAD_RATIO, max_side=MAX_CROP_SIDE):
    """Crop one tile from the ORIGINAL image. box = pixel coordinates (x0, y0, x1, y1) on this image.
    The crop is then downscaled so its longer side is at most max_side (the model input is only 224).
    Used both for the training crops and for E's inference crops."""
    return limit_size(img.crop(crop_box_coords(box_xyxy, img.width, img.height, pad)), max_side)


def letterbox(img, size=IMG_SIZE, fill=FILL_RGB):
    """Resize keeping the aspect ratio to fit size x size and pad the rest with the mean color
    (no stretching, so upright and sideways tiles keep their shape)."""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(img.resize((nw, nh), Image.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _crop_one_image(job, dst_root, ambiguous, min_box):
    img_path, img_w, img_h, anns = job
    img, how = load_image_for_annotations(img_path, img_w, img_h, ambiguous)
    rows = []
    for a in anns:
        rec = dict(a, load_mode=how)
        if img.size != (img_w, img_h):
            rec["status"] = "size_mismatch " + str(img.size)
            rows.append(rec)
            continue
        x0, y0 = max(0.0, a["x"]), max(0.0, a["y"])
        x1, y1 = min(float(img_w), a["x"] + a["w"]), min(float(img_h), a["y"] + a["h"])
        rec.update(box_x0=x0, box_y0=y0, box_x1=x1, box_y1=y1)
        if x1 - x0 < min_box or y1 - y0 < min_box:
            rec["status"] = "degenerate"
            rows.append(rec)
            continue
        cx0, cy0, cx1, cy1 = crop_box_coords((x0, y0, x1, y1), img_w, img_h)
        rel = a["split"] + "/" + class_dir(a["label"]) + "/" + a["crop_id"] + ".jpg"
        crop = crop_tile(img, (x0, y0, x1, y1))   # same function E uses at inference
        crop.save(os.path.join(str(dst_root), rel), quality=95, subsampling=0)
        rec.update(crop_x0=cx0, crop_y0=cy0, crop_x1=cx1, crop_y1=cy1, crop_w=crop.width, crop_h=crop.height,
                   rel_path=rel, status="ok")
        rows.append(rec)
    return rows


def crop_annotations(table, dst_root, ambiguous="transpose", min_box=2.0, max_workers=None, desc="cropping"):
    """Crop annotated boxes (one row per box) into single-tile JPEGs (quality 95) saved as
    dst_root/{split}/{00_1m}/{crop_id}.jpg.
    table needs columns: crop_id split label code cat_id image_id ann_id file_name img_path img_w img_h x y w h
    (x, y, w, h = COCO bbox). Returns one record per box; status == 'ok' means the crop was saved."""
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    try:
        from tqdm.auto import tqdm
    except ImportError:
        def tqdm(it, **kw):
            return it
    for s in table["split"].unique():
        for c in range(NUM_CLASSES):
            os.makedirs(os.path.join(str(dst_root), s, class_dir(c)), exist_ok=True)
    cols = ["crop_id", "split", "label", "code", "cat_id", "image_id", "ann_id", "file_name",
            "img_w", "img_h", "x", "y", "w", "h"]
    jobs = []
    for _, g in table.groupby(["split", "image_id"], sort=False):
        r0 = g.iloc[0]
        jobs.append((str(r0["img_path"]), int(r0["img_w"]), int(r0["img_h"]), g[cols].to_dict("records")))
    rows = []
    workers = max_workers or max(4, 2 * (os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = ex.map(lambda j: _crop_one_image(j, dst_root, ambiguous, min_box), jobs)
        for r in tqdm(it, total=len(jobs), desc=desc):
            rows.extend(r)
    return pd.DataFrame(rows)


META_COLS = ["crop_id", "split", "label", "code", "name", "rel_path", "cat_id", "image_id", "ann_id", "file_name",
             "img_w", "img_h", "box_x0", "box_y0", "box_x1", "box_y1",
             "crop_x0", "crop_y0", "crop_x1", "crop_y1", "crop_w", "crop_h", "load_mode"]


def finalize_crop_log(log):
    """Keep the successfully cropped rows and format them like crops_metadata.csv."""
    m = log[log["status"] == "ok"].copy()
    m["name"] = m["label"].map(lambda i: NAMES_EN[int(i)])
    for c in ["crop_x0", "crop_y0", "crop_x1", "crop_y1", "crop_w", "crop_h", "label", "cat_id"]:
        m[c] = m[c].astype(int)
    return m[META_COLS].sort_values(["split", "label", "crop_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- preprocessing / augmentation
class Letterbox:
    def __init__(self, size=IMG_SIZE, fill=FILL_RGB):
        self.size, self.fill = size, fill

    def __call__(self, img):
        return letterbox(img, self.size, self.fill)


class RandomBoxJitter:
    """Training augmentation: randomly re-crop inside the saved crop (box + 10% per side) to simulate
    detector boxes that are too large, too small or shifted. Keeps a random fraction in [min_keep, 1]
    of the width and of the height, at a random position."""
    def __init__(self, min_keep=0.85, p=0.9):
        self.min_keep, self.p = min_keep, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        cw = max(1, round(w * random.uniform(self.min_keep, 1.0)))
        ch = max(1, round(h * random.uniform(self.min_keep, 1.0)))
        x0, y0 = random.randint(0, w - cw), random.randint(0, h - ch)
        return img.crop((x0, y0, x0 + cw, y0 + ch))


class RandomRot90:
    """With probability p rotate by 90/180/270 degrees (discarded tiles can lie sideways or upside down,
    and no tile turns into a different tile when rotated)."""
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            op = random.choice([Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                                Image.Transpose.ROTATE_270])
            return img.transpose(op)
        return img


def build_train_transform(size=IMG_SIZE):
    return T.Compose([
        RandomBoxJitter(min_keep=0.85, p=0.9),
        Letterbox(size),
        RandomRot90(p=0.5),
        T.RandomApply([T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.85, 1.10),
                                      shear=5, fill=FILL_RGB)], p=0.7),
        T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)], p=0.8),
        T.RandomGrayscale(p=0.1),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_eval_transform(size=IMG_SIZE):
    """Preprocessing for evaluation / inference (D's DINOv2 uses it too): letterbox to 224 ->
    ImageNet normalization."""
    return T.Compose([Letterbox(size), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class CropDataset(Dataset):
    """Reads crops. df needs columns rel_path (relative to crops_root) and label. Returns (tensor, label)."""
    def __init__(self, df, crops_root, transform):
        self.paths = [os.path.join(str(crops_root), p) for p in df["rel_path"].tolist()]
        self.labels = [int(v) for v in df["label"].tolist()]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i]


# ---------------------------------------------------------------- model
def build_resnet50(num_classes=NUM_CLASSES, pretrained=True):
    from torchvision.models import resnet50, ResNet50_Weights
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


def save_classifier(path, model, extra=None):
    ckpt = {
        "arch": "resnet50",
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "num_classes": NUM_CLASSES, "tenhou_codes": list(TENHOU_CODES), "names_en": list(NAMES_EN),
        "img_size": IMG_SIZE, "pad_ratio": PAD_RATIO,
        "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "common_version": __version__,
    }
    ckpt.update(extra or {})
    torch.save(ckpt, str(path))


def load_classifier(path, device=None):
    """For E: load the trained ResNet-50 in eval mode (on the GPU if available, otherwise the CPU)."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if ckpt.get("tenhou_codes") != TENHOU_CODES:
        raise ValueError("the checkpoint's class order differs from mahjong_common")
    if ckpt.get("pad_ratio") != PAD_RATIO or ckpt.get("img_size") != IMG_SIZE:
        raise ValueError("the checkpoint's crop / input-size settings differ from mahjong_common; "
                         "use the same version of mahjong_common.py")
    model = build_resnet50(ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model


@torch.no_grad()
def classify_crops(model, crops, batch_size=64, amp=True):
    """crops: list of PIL images produced by crop_tile. Returns (predicted indices ndarray[N], probs ndarray[N, 34])."""
    tf = build_eval_transform()
    device = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(crops), batch_size):
        batch = [c if isinstance(c, Image.Image) else Image.fromarray(np.asarray(c)) for c in crops[i:i + batch_size]]
        x = torch.stack([tf(c.convert("RGB")) for c in batch]).to(device)
        if device.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(amp and device.type == "cuda")):
            logits = model(x)
        out.append(torch.softmax(logits.float(), dim=1).cpu())
    probs = torch.cat(out).numpy() if out else np.zeros((0, NUM_CLASSES), dtype=np.float32)
    return probs.argmax(1), probs


def classify_boxes(model, img, boxes_xyxy, batch_size=64):
    """Convenience for E: one original image + detector boxes -> [(tenhou code, confidence), ...],
    in the same order as boxes."""
    crops = [crop_tile(img, b) for b in boxes_xyxy]
    pred, probs = classify_crops(model, crops, batch_size=batch_size)
    return [(TENHOU_CODES[int(p)], float(probs[i, p])) for i, p in enumerate(pred)]


# ---------------------------------------------------------------- metrics / splits / utilities
def compute_metrics(y_true, y_pred):
    """Shared metrics: top-1 accuracy + macro-F1. Macro-F1 averages over the classes present in y_true
    (all 34 on the official test set; classes missing from the self-collected set are not counted as 0)."""
    from sklearn.metrics import accuracy_score, f1_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"top1": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, labels=np.unique(y_true),
                                       average="macro", zero_division=0))}


def make_kshot_splits(train_df, seeds=(0, 1, 2), k_max=10):
    """For each seed and class, shuffle the training crops and keep the first k_max (rank 0..k_max-1).
    k-shot = rank < k, so within one seed the 1-shot set is inside the 5-shot set, which is inside the 10-shot set."""
    import pandas as pd
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for c in range(NUM_CLASSES):
            ids = sorted(train_df.loc[train_df["label"] == c, "crop_id"].tolist())
            if len(ids) < k_max:
                raise ValueError(f"class {TENHOU_CODES[c]} has only {len(ids)} training crops, "
                                 f"not enough for {k_max}-shot")
            for rank, j in enumerate(rng.permutation(len(ids))[:k_max]):
                rows.append({"seed": int(seed), "label": c, "code": TENHOU_CODES[c],
                             "rank": rank, "crop_id": ids[int(j)]})
    return pd.DataFrame(rows)


def kshot_ids(splits_df, k, seed):
    """crop_ids of the training crops for (k, seed): 34 * k ids."""
    sub = splits_df[(splits_df["seed"] == seed) & (splits_df["rank"] < k)]
    if len(sub) != k * NUM_CLASSES:
        raise ValueError(f"kshot_splits has no complete set for k={k}, seed={seed}")
    return sub["crop_id"].tolist()


def _zip_marker(zip_path, dest_dir):
    return Path(dest_dir) / "crops" / (".unzipped_" + Path(zip_path).stem)


def ensure_crops(zip_path, dest_dir="/content"):
    """Unzip crops.zip into dest_dir/crops (skipped if already done) and return the crops root.
    All paths inside the zip start with crops/, so several zips (e.g. crops.zip and selfshot_crops.zip)
    can share one root."""
    marker = _zip_marker(zip_path, dest_dir)
    if not marker.exists():
        with zipfile.ZipFile(str(zip_path)) as z:
            z.extractall(str(dest_dir))
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    return Path(dest_dir) / "crops"


def mark_extracted(zip_path, dest_dir):
    """Mark a zip as extracted when the local crops already match it (just cropped and zipped),
    so ensure_crops does not unzip it again."""
    marker = _zip_marker(zip_path, dest_dir)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def to_hand_string(codes):
    """['1m','2m','3m','5p','1z','1z'] -> '123m5p11z' (the notation used by the mahjong library)."""
    groups = {"m": [], "p": [], "s": [], "z": []}
    for c in codes:
        groups[c[1]].append(c[0])
    return "".join("".join(sorted(v)) + k for k, v in groups.items() if v)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
