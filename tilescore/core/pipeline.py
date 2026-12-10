"""TileScore core: end-to-end mahjong recognition pipeline (Task 3, Minhao).

    photo -> detector (YOLO26n | RF-DETR-S) -> boxes -> crop_tile -> classifier (ResNet-50 | DINOv2) -> tiles -> hand

Both detectors were trained on all 34 tile classes, so each one can also label tiles by itself.
`classifier=None` gives that "detector-only" baseline, the reference the two-stage design must beat.

All cropping, preprocessing and the class order come from the team's shared `mahjong_common.py`
(Task 2, Vicky) so the inputs here match the classifiers' training exactly.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import mahjong_common as mc

ROOT = Path(__file__).resolve().parent.parent      # the tilescore/ folder
MODELS = ROOT / "models"
WEIGHTS = {
    "yolo26n": MODELS / "yolo26n_best.pt",              # Problem 1 detector
    "rfdetr_small": MODELS / "rfdetr_small_best.pth",   # Problem 1 detector
    "resnet50": MODELS / "resnet50_full.pt",            # Problem 2 classifier
    "dinov2": MODELS / "dinov2_finetuned_full.pt",      # Problem 2 classifier
}
# Override any model with an environment variable, e.g. a retrained classifier:
#   TILESCORE_DINOV2=models/dinov2_retrained.pt uv run streamlit run app.py
for _k in WEIGHTS:
    _env = os.environ.get(f"TILESCORE_{_k.upper()}")
    if _env:
        WEIGHTS[_k] = (ROOT / _env) if not Path(_env).is_absolute() else Path(_env)
DETECTORS = {"yolo26n": "YOLO26n", "rfdetr_small": "RF-DETR Small"}
CLASSIFIERS = {"none": "Detector's own label", "resnet50": "ResNet-50", "dinov2": "DINOv2 ViT-S/14"}

# Detectors were trained on the Roboflow COCO export: category ids 1..34 in alphabetical name order
# (Bamboo 1 .. White). class_map.json maps them to the shared Tenhou order used everywhere else.
_CLASS_MAP = json.loads((MODELS / "class_map.json").read_text())
DET_TO_TENHOU = np.array([_CLASS_MAP["coco_category_id_to_label"][str(i + 1)] for i in range(34)])

SUIT_NAMES = {"m": "Characters", "p": "Circles", "s": "Bamboo", "z": "Honors"}
SUIT_COLORS = {"m": (220, 53, 69), "p": (13, 110, 253), "s": (25, 135, 84), "z": (111, 66, 193)}


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


MAX_SIDE = 4608  # larger uploads are downscaled before inference (dataset photos are at most 4608 px)


def prepare(img: Image.Image) -> Image.Image:
    """Step 1 (decode): turn the photo upright from its EXIF tag, convert to RGB, cap the longer side."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    return img


_VERSIONS: dict = {}


def model_version(name) -> str | None:
    """Version tag of a model's weights: '<file name>@<first 12 hex of its SHA-256>'. Changes whenever the
    weights file changes (e.g. a TILESCORE_* override), so every prediction can be traced to exact weights."""
    if name in (None, "none"):
        return None
    path = WEIGHTS[name]
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _VERSIONS:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _VERSIONS[key] = f"{path.name}@{h.hexdigest()[:12]}"
    return _VERSIONS[key]


def model_versions(detector, classifier) -> dict:
    return {"detector": model_version(detector), "classifier": model_version(classifier)}


# ---------------------------------------------------------------- detectors
@dataclass
class Detections:
    boxes: np.ndarray    # [N, 4] xyxy pixels on the input image
    scores: np.ndarray   # [N]
    labels: np.ndarray   # [N] Tenhou index (0..33) of the detector's own class prediction

    def __len__(self):
        return len(self.scores)

    def filter(self, keep):
        return Detections(self.boxes[keep], self.scores[keep], self.labels[keep])


def _empty():
    return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


class YoloDetector:
    name = "yolo26n"

    def __init__(self, weights=WEIGHTS["yolo26n"], device=None):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device = device or device_name()

    def __call__(self, img: Image.Image, conf=0.25, iou=0.7, imgsz=640) -> Detections:
        r = self.model.predict(img, imgsz=imgsz, conf=conf, iou=iou, max_det=300,
                               device=0 if self.device == "cuda" else "cpu", verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return _empty()
        b = r.boxes
        return Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                          DET_TO_TENHOU[b.cls.cpu().numpy().astype(int)])


class RFDETRDetector:
    name = "rfdetr_small"

    def __init__(self, weights=WEIGHTS["rfdetr_small"], device=None):
        import logging
        logging.getLogger("rf-detr").setLevel(logging.ERROR)
        from rfdetr import RFDETR
        self.model = RFDETR.from_checkpoint(str(weights))

    def __call__(self, img: Image.Image, conf=0.25, iou=None, imgsz=None) -> Detections:
        d = self.model.predict(img, threshold=conf)
        cls = np.asarray(d.class_id).astype(int)
        keep = cls < 34   # id 34 = the extra "no-object" logit, only appears at very low thresholds
        if not keep.any():
            return _empty()
        return Detections(np.asarray(d.xyxy, np.float32)[keep], np.asarray(d.confidence, np.float32)[keep],
                          DET_TO_TENHOU[cls[keep]])


def load_detector(name):
    return {"yolo26n": YoloDetector, "rfdetr_small": RFDETRDetector}[name]()


def load_classifier(name):
    if name in (None, "none"):
        return None
    if name == "resnet50":
        return mc.load_classifier(WEIGHTS["resnet50"])
    if name == "dinov2":
        from .dinov2_classifier import load_dinov2_finetuned
        return load_dinov2_finetuned(WEIGHTS["dinov2"])
    raise KeyError(name)


def classify(model, name, crops):
    """Returns (pred idx [N], probs [N, 34]). DINOv2 runs in fp32 as in its evaluation (amp=False)."""
    if not crops:
        return np.zeros(0, np.int64), np.zeros((0, mc.NUM_CLASSES), np.float32)
    return mc.classify_crops(model, crops, batch_size=64, amp=(name == "resnet50"))


def clip_boxes(det: Detections, w, h) -> Detections:
    b = det.boxes.copy()
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    return Detections(b[keep], det.scores[keep], det.labels[keep])


def agnostic_nms(det: Detections, iou=0.7) -> Detections:
    """Remove duplicate boxes on the same tile that carry different class labels. Per-class NMS
    (the detector default) keeps them, and once a classifier relabels both they become a duplicate."""
    if len(det) == 0:
        return det
    from torchvision.ops import nms
    keep = nms(torch.from_numpy(det.boxes), torch.from_numpy(det.scores), iou).numpy()
    return det.filter(np.sort(keep))


# ---------------------------------------------------------------- pipeline
@dataclass
class Tile:
    box: tuple
    det_score: float
    det_label: int
    label: int          # final label (classifier's, or the detector's when classifier is None)
    prob: float         # classifier softmax prob of `label` (det_score when classifier is None)
    agree: bool         # detector and classifier agree

    @property
    def code(self):
        return mc.TENHOU_CODES[self.label]

    @property
    def name(self):
        return mc.NAMES_EN[self.label]


@dataclass
class Result:
    tiles: list
    timings_ms: dict = field(default_factory=dict)

    @property
    def codes(self):
        return [t.code for t in self.tiles]

    @property
    def hand(self):
        return mc.to_hand_string(self.codes)


class Pipeline:
    """Holds loaded models (load each once; the Streamlit app caches this object)."""

    def __init__(self):
        self.detectors, self.classifiers = {}, {}

    def detector(self, name):
        if name not in self.detectors:
            self.detectors[name] = load_detector(name)
        return self.detectors[name]

    def classifier(self, name):
        if name not in self.classifiers:
            self.classifiers[name] = load_classifier(name)
        return self.classifiers[name]

    def detect(self, img, detector="rfdetr_small", conf=0.25, dedup=True):
        det = clip_boxes(self.detector(detector)(img, conf=conf), img.width, img.height)
        return agnostic_nms(det) if dedup else det

    def label(self, img, det: Detections, classifier="dinov2"):
        if classifier in (None, "none") or len(det) == 0:
            return det.labels.copy(), det.scores.copy()
        crops = [mc.crop_tile(img, b) for b in det.boxes]
        pred, probs = classify(self.classifier(classifier), classifier, crops)
        return pred.astype(int), probs[np.arange(len(pred)), pred]

    def run(self, img: Image.Image, detector="rfdetr_small", classifier="dinov2", conf=0.25, dedup=True) -> Result:
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        sync(); t0 = time.perf_counter()
        det = self.detect(img, detector, conf, dedup)
        sync(); t1 = time.perf_counter()
        labels, probs = self.label(img, det, classifier)
        sync(); t2 = time.perf_counter()
        tiles = [Tile(tuple(float(v) for v in b), float(s), int(dl), int(l), float(p), int(dl) == int(l))
                 for b, s, dl, l, p in zip(det.boxes, det.scores, det.labels, labels, probs)]
        # reading order: top-to-bottom rows, then left-to-right
        if tiles:
            h = np.median([t.box[3] - t.box[1] for t in tiles])
            tiles.sort(key=lambda t: (round(((t.box[1] + t.box[3]) / 2) / max(h, 1)), t.box[0]))
        return Result(tiles, {"detect": (t1 - t0) * 1e3, "classify": (t2 - t1) * 1e3, "total": (t2 - t0) * 1e3})


# ---------------------------------------------------------------- drawing
def _font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(img: Image.Image, result: Result, max_side=1600, show_conf=True) -> Image.Image:
    """Downscaled copy of img with one colored box + label per tile (red = characters, blue = circles,
    green = bamboo, purple = honors; dashed-looking thin outline when detector and classifier disagree)."""
    s = min(1.0, max_side / max(img.size))
    out = img.resize((round(img.width * s), round(img.height * s))) if s < 1 else img.copy()
    d = ImageDraw.Draw(out)
    hs = [t.box[3] - t.box[1] for t in result.tiles]
    fsize = int(np.clip((np.median(hs) * s if hs else 30) * 0.22, 11, 36))
    font = _font(fsize)
    lw = max(2, fsize // 6)
    for t in result.tiles:
        x0, y0, x1, y1 = (v * s for v in t.box)
        color = SUIT_COLORS[t.code[1]]
        d.rectangle((x0, y0, x1, y1), outline=color, width=lw if t.agree else max(1, lw // 2))
        text = f"{t.code} {t.prob:.0%}" if show_conf else t.code
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y0 - th - 6 if y0 - th - 6 > 0 else y0
        d.rectangle((x0, ty, x0 + tw + 8, ty + th + 6), fill=color)
        d.text((x0 + 4, ty + 3 - tb[1]), text, fill="white", font=font)
    return out
