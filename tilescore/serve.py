"""TileScore inference service: POST /read with a photo returns the hand, each tile's box, label and confidence,
the score, timings and model versions (the interface on the Model Operations slide).

Same pipeline and scoring code as the Streamlit demo (core/), so both give the same answer for the same photo:
decode -> detect -> class-agnostic NMS -> crop -> classify -> build hand + score, flag tiles under 60%.

Run (inside tilescore/):
    uv run uvicorn serve:app --port 8000
Then open http://localhost:8000/docs to try it in the browser, or:
    curl -F photo=@samples/ready_train_001676_013tiles.jpg http://localhost:8000/read
"""
from __future__ import annotations

import io
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import core.pipeline as mp
from core import chinese_scoring as cn
from core import mahjong_common as mc
from core.hand_analysis import score_tiles

API_VERSION = "1.0.0"
DEFAULT_DETECTOR, DEFAULT_CLASSIFIER = "rfdetr_small", "dinov2"   # the champion pair (97.05% tile accuracy)
MAX_UPLOAD_BYTES = 40 * 1024 * 1024

pipe = mp.Pipeline()
_gpu = threading.Lock()   # one inference at a time: the models are shared and not thread-safe


def _preload():
    """Load models at start-up so no request pays the load time. TILESCORE_PRELOAD=default loads only the
    champion pair (faster start); the default "all" loads all four models."""
    pairs = ([(DEFAULT_DETECTOR, DEFAULT_CLASSIFIER)] if os.environ.get("TILESCORE_PRELOAD") == "default"
             else [(d, c) for d in mp.DETECTORS for c in ("resnet50", "dinov2")])
    blank = Image.new("RGB", (640, 480), (200, 200, 200))
    for d, c in pairs:
        pipe.detector(d)
        pipe.classifier(c)
        pipe.run(blank, d, c)                                         # warm the detector
        mp.classify(pipe.classifier(c), c, [Image.new("RGB", (120, 160), (230, 230, 230))] * 8)   # and classifier
        mp.model_versions(d, c)                                       # hash the weights once


@asynccontextmanager
async def lifespan(_app):
    _preload()
    yield


DESCRIPTION = """
Read a photo of mahjong tiles and score the hand: the TileScore pipeline as a web service.

**Pipeline** (same code as the Streamlit demo, so both give the same answer for the same photo):
1. **Decode**: turn the photo upright (EXIF), cap the longer side at 4,608 px
2. **Detect**: RF-DETR Small or YOLO26n at 640 px
3. **De-duplicate**: class-agnostic NMS, one box per physical tile
4. **Crop**: each tile from the full-resolution photo, +10% padding
5. **Classify**: DINOv2 ViT-S/14 or ResNet-50 (or keep the detector's own label)
6. **Build hand**: score it under Japanese riichi or Chinese Official rules; flag tiles under 60% confidence

All four models load at start-up. **Try it:** open `POST /read` below, click *Try it out*, choose a photo
(e.g. `samples/ready_train_001676_013tiles.jpg`) and click *Execute*.

From a terminal: `curl -F photo=@samples/ready_train_001676_013tiles.jpg http://localhost:8000/read`
"""

app = FastAPI(title="TileScore API", version=API_VERSION, lifespan=lifespan, description=DESCRIPTION,
              openapi_tags=[{"name": "read", "description": "Read and score a photo"},
                            {"name": "service", "description": "Service status"}])


# ---------------------------------------------------------------- response models (shown on the docs page)
class TileOut(BaseModel):
    box_xyxy: list[float] = Field(description="Tile box in pixels of the upright photo: [x0, y0, x1, y1]",
                                  examples=[[606.0, 92.0, 912.5, 403.3]])
    code: str = Field(description="Final tile label in Tenhou notation: 1m-9m characters, 1p-9p circles (dots), "
                                  "1s-9s bamboo, 1z-7z East, South, West, North, White, Green, Red", examples=["7p"])
    name: str = Field(description="Readable tile name", examples=["Circle 7"])
    confidence: float = Field(description="Classifier probability of `code` (the detector score when "
                                          "classifier = none)", examples=[0.8935])
    flagged: bool = Field(description="confidence < low_thr: a person should confirm this tile")
    set_aside: bool = Field(description="Left out of the hand to make it scoreable (e.g. a flower tile)")
    detector_label: str = Field(description="The detector's own label for this box", examples=["7p"])
    detector_score: float = Field(description="Detector confidence for the box", examples=[0.867])
    detector_agrees: bool = Field(description="Detector and classifier gave the same label")


class FanOut(BaseModel):
    fan: int
    name: str


class OverLimitOut(BaseModel):
    code: str
    count: int = Field(description="Copies read; a set has only 4 of each tile")


class SettingsOut(BaseModel):
    seat: str
    round_wind: str
    tsumo: bool
    riichi: bool
    flowers: int | None


class ScoreOut(BaseModel):
    rules: Literal["riichi", "chinese"]
    status: Literal["win", "win_no_yaku", "ready", "not_ready", "wrong_size", "invalid"] = Field(
        description="win = complete, scoring hand · win_no_yaku = complete but no scoring pattern · "
                    "ready = 13 tiles, one away (see waits) · not_ready = further away · "
                    "wrong_size = not 13 or 14 tiles · invalid = more than 4 copies of a tile (a misread)")
    headline: str = Field(examples=["Ready (tenpai)"])
    detail: str = Field(examples=["Waiting on 3p."])
    points: int | None = Field(description="Riichi: points (Chinese: total points)")
    han: int | None = Field(description="Riichi only")
    fu: int | None = Field(description="Riichi only")
    yaku: list = Field(description="Riichi: scoring patterns")
    fan: int | None = Field(description="Chinese only: total fan, flowers included")
    fans: list[FanOut] = Field(description="Chinese only: scoring patterns")
    win_tile: str | None = Field(description="Winning tile of the best reading (14-tile hands)")
    waits: list[str] = Field(description="Tiles that would complete a ready 13-tile hand", examples=[["3p"]])
    shanten: int | None = Field(description="-1 = complete, 0 = ready, n = n tiles from ready")
    over_limit: list[OverLimitOut] = Field(description="Tiles read more than 4 times")
    settings: SettingsOut


class TimingsOut(BaseModel):
    decode: float = Field(description="Step 1, ms")
    detect: float = Field(description="Steps 2-3, ms")
    classify: float = Field(description="Steps 4-5, ms")
    total: float = Field(description="detect + classify, ms: the per-photo time reported on the slides")
    score: float = Field(description="Step 6, ms")
    request: float = Field(description="Whole request, ms")


class ModelVersionsOut(BaseModel):
    detector: str = Field(examples=["rfdetr_small_best.pth@6e1b24dfef70"],
                          description="<weights file>@<first 12 hex of its SHA-256>")
    classifier: str | None = Field(examples=["dinov2_finetuned_full.pt@4eb90b55af32"],
                                   description="null when classifier = none")


class PipelineOut(BaseModel):
    detector: str
    classifier: str
    conf: float
    low_thr: float
    class_agnostic_nms: bool
    device: str = Field(examples=["cuda"])
    api_version: str


class ImageOut(BaseModel):
    filename: str | None
    width: int
    height: int


class ReadResponse(BaseModel):
    hand: str = Field(description="The tiles as a hand string (all tiles found, in reading order, grouped by "
                                  "suit)", examples=["1122233456788p"])
    n_tiles: int = Field(examples=[13])
    n_flagged: int = Field(description="Tiles below low_thr", examples=[0])
    retake: bool = Field(description="True when the photo cannot be scored (wrong tile count or an impossible "
                                     "count): ask for a new photo")
    message: str = Field(description="One-line verdict for the player", examples=["Ready (tenpai). Waiting on 3p."])
    tiles: list[TileOut] = Field(description="Every tile found, in reading order (top-to-bottom, left-to-right)")
    score: ScoreOut
    timings_ms: TimingsOut
    model_versions: ModelVersionsOut
    pipeline: PipelineOut
    image: ImageOut


class HealthResponse(BaseModel):
    status: str = Field(examples=["ok"])
    api_version: str
    device: str = Field(examples=["cuda"])
    loaded: dict[str, list[str]] = Field(description="Models loaded in memory",
                                         examples=[{"detectors": ["rfdetr_small", "yolo26n"],
                                                    "classifiers": ["dinov2", "resnet50"]}])
    chinese_rules_available: bool
    model_versions: dict[str, str] = Field(description="Version tag of every model's weights",
                                           examples=[{"rfdetr_small": "rfdetr_small_best.pth@6e1b24dfef70"}])


class ErrorOut(BaseModel):
    detail: str


@app.get("/health", response_model=HealthResponse, tags=["service"], summary="Service status and model versions")
def health():
    """Is the service up, which device it runs on, which models are loaded, and the version of each model."""
    return {"status": "ok", "api_version": API_VERSION, "device": mp.device_name(),
            "loaded": {"detectors": sorted(pipe.detectors), "classifiers": sorted(pipe.classifiers)},
            "chinese_rules_available": cn.AVAILABLE,
            "model_versions": {k: mp.model_version(k) for k in mp.WEIGHTS}}


WIND = Literal["East", "South", "West", "North"]


@app.post("/read", response_model=ReadResponse, tags=["read"], summary="Read a photo of mahjong tiles and score it",
          responses={400: {"model": ErrorOut, "description": "Not an image, or Chinese rules not installed"},
                     413: {"model": ErrorOut, "description": "Photo larger than 40 MB"}})
def read(
    photo: UploadFile = File(..., description="**Required.** Photo of one player's hand: jpg, png or webp, up "
                                              "to 40 MB. Face-up tiles, roughly top-down, good light."),
    detector: Literal["rfdetr_small", "yolo26n"] = Form(
        DEFAULT_DETECTOR, description="Problem 1 model that finds the tiles. **`rfdetr_small`** (default): RF-DETR "
                                      "Small, most accurate. **`yolo26n`**: YOLO26n, fastest (the edge option)."),
    classifier: Literal["dinov2", "resnet50", "none"] = Form(
        DEFAULT_CLASSIFIER, description="Problem 2 model that names each tile. **`dinov2`** (default): DINOv2 "
                                        "ViT-S/14, best accuracy and best on new tile designs. **`resnet50`**: "
                                        "ResNet-50. **`none`**: keep the detector's own label (the baseline)."),
    rules: Literal["riichi", "chinese"] = Form(
        "riichi", description="Scoring rules. **`riichi`** (default): Japanese riichi. **`chinese`**: Chinese "
                              "Official (Guobiao), 8 fan minimum."),
    seat: WIND = Form("East", description="Player's seat wind: `East` (default), `South`, `West` or `North`."),
    round_wind: WIND = Form("East", description="Round (prevailing) wind: `East` (default), `South`, `West` "
                                                "or `North`."),
    tsumo: bool = Form(True, description="How the hand was won. `true` (default): self-draw (tsumo). `false`: "
                                         "on a discard (ron)."),
    riichi: bool = Form(False, description="Riichi declared. Riichi rules only. Default `false`."),
    flowers: int = Form(-1, ge=-1, le=8, description="Chinese rules only: number of flower tiles, 0-8. "
                                                      "Default `-1`: automatic, count the tiles set aside as "
                                                      "uncertain as flowers."),
    conf: float = Form(0.25, ge=0.01, le=0.99, description="Detection confidence threshold, 0.01-0.99. Default "
                                                            "`0.25`, the operating point of every evaluation."),
    low_thr: float = Form(0.6, ge=0.0, le=1.0, description="Flag tiles whose confidence is below this, 0-1. "
                                                            "Default `0.6`. Flagged tiles should be confirmed by "
                                                            "a person."),
):
    """Runs the full pipeline on one photo and returns the hand, every tile's box, label and confidence, the
    score under the chosen rules, timings and the version of each model used.

    If the photo does not hold a 13- or 14-tile hand, `retake` is true and `message` says why. Tiles below
    `low_thr` are flagged; when leaving them out makes the hand scoreable (e.g. flower tiles, which the models
    were not trained on), they are set aside and the rest is scored."""
    flowers = None if flowers < 0 else flowers
    if rules == "chinese" and not cn.AVAILABLE:
        raise HTTPException(400, "Chinese Official rules need PyMahjongGB: run `uv sync --extra chinese`.")
    data = photo.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Photo larger than {MAX_UPLOAD_BYTES // 2**20} MB.")

    t0 = time.perf_counter()
    try:
        img = mp.prepare(Image.open(io.BytesIO(data)))                    # 1 decode
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(400, f"Could not read the photo as an image: {e}") from None
    t_decode = (time.perf_counter() - t0) * 1e3

    with _gpu:
        res = pipe.run(img, detector, classifier, conf, dedup=True)      # 2-5 detect, NMS, crop, classify

    t1 = time.perf_counter()
    rep, set_aside = score_tiles(res.tiles, low_thr, seat=seat, rnd=round_wind, tsumo=tsumo,   # 6 build hand
                                 riichi=riichi, rules=rules, flowers=flowers)
    t_score = (time.perf_counter() - t1) * 1e3

    aside = {id(t) for t in set_aside}
    tiles = [{"box_xyxy": [round(v, 1) for v in t.box], "code": t.code, "name": t.name,
              "confidence": round(t.prob, 4), "flagged": t.prob < low_thr, "set_aside": id(t) in aside,
              "detector_label": mc.TENHOU_CODES[t.det_label], "detector_score": round(t.det_score, 4),
              "detector_agrees": t.agree} for t in res.tiles]
    retake = rep.status in ("invalid", "wrong_size")
    return {
        "hand": res.hand,
        "n_tiles": len(tiles),
        "n_flagged": sum(t["flagged"] for t in tiles),
        "retake": retake,
        "message": f"{rep.headline}. {rep.detail}".strip(),
        "tiles": tiles,
        "score": {"rules": rules, "status": rep.status, "headline": rep.headline, "detail": rep.detail,
                  "points": rep.points, "han": rep.han, "fu": rep.fu, "yaku": rep.yaku,
                  "fan": rep.fan, "fans": [{"fan": f, "name": n} for f, n in rep.fans],
                  "win_tile": rep.win_tile, "waits": rep.waits, "shanten": rep.shanten,
                  "over_limit": [{"code": c, "count": n} for c, n in rep.over_limit],
                  "settings": {"seat": seat, "round_wind": round_wind, "tsumo": tsumo, "riichi": riichi,
                               "flowers": flowers}},
        "timings_ms": {"decode": round(t_decode, 1), **{k: round(v, 1) for k, v in res.timings_ms.items()},
                       "score": round(t_score, 1),   # "total" = detect + classify, as on the slides
                       "request": round((time.perf_counter() - t0) * 1e3, 1)},
        "model_versions": mp.model_versions(detector, classifier),
        "pipeline": {"detector": detector, "classifier": classifier, "conf": conf, "low_thr": low_thr,
                     "class_agnostic_nms": True, "device": mp.device_name(), "api_version": API_VERSION},
        "image": {"filename": photo.filename, "width": img.width, "height": img.height},
    }
