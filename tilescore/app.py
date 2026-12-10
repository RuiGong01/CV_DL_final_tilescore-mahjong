"""TileScore: snap a photo of mahjong tiles, get the hand and its score.

Streamlit front end for the end-to-end system (Task 1 detectors + Task 2 classifiers + Task 3 integration).
Run (inside tilescore/):  uv run streamlit run app.py
All four models are loaded into the GPU once, on the first page load after the server starts.

Layout: each tab owns its settings. "Score a hand" has a settings panel on its left (photo, models, scoring rules);
"Compare models" has its own control bar (photo, comparison, rules). The sidebar holds only the detection thresholds,
which both tabs share.
"""
import base64
import hashlib
import io
import json
import os
import random
import urllib.request
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

import core.pipeline as mp
from core import chinese_scoring as cn
from core.hand_analysis import RULES, WINDS, analyse, score_tiles
from core.pipeline import mc

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "samples"
TEST_DIR = HERE / "data" / "mahjong-vtacs-mexax-m4vyu-sjtd-2" / "test"   # 214 labelled test photos (if present)
API_URL = os.environ.get("TILESCORE_API_URL", "http://localhost:8000").rstrip("/")   # serve.py (FastAPI)

# Unicode mahjong glyphs in the shared Tenhou order (1m..9m, 1p..9p, 1s..9s, E S W N White Green Red)
GLYPH = ([chr(0x1F007 + i) for i in range(9)] + [chr(0x1F019 + i) for i in range(9)]
         + [chr(0x1F010 + i) for i in range(9)]
         + [chr(c) for c in (0x1F000, 0x1F001, 0x1F002, 0x1F003, 0x1F006, 0x1F005, 0x1F004)])
HEX = {k: "#%02x%02x%02x" % v for k, v in mp.SUIT_COLORS.items()}
STATUS_STYLE = {  # status -> (accent colour, icon)
    "win": ("#0aac23", "🏆"), "ready": ("#257de0", "⏳"), "not_ready": ("#8a8a8a", "🧩"),
    "win_no_yaku": ("#f2a600", "⚠️"), "wrong_size": ("#8a8a8a", "📷"), "invalid": ("#dc3c3d", "⛔"),
}
PRESETS = {  # label -> (detector, classifier)
    "🏆 Best": ("rfdetr_small", "dinov2"),
    "⚡ Fast": ("yolo26n", "resnet50"),
    "🔧 Custom": None,
}
RULE_LABEL = {"riichi": "🇯🇵 Riichi", "chinese": "🇨🇳 Chinese"}
HILITE = (255, 196, 0)       # agreement view: "only this model found it" / "the models disagree"
WRONG = (230, 30, 45)        # answer-key view: wrong label or false alarm
MISSED = (255, 255, 255)     # dashed: a tile this model missed
SAMPLE_ORDER = ("sample_05_", "ready_train_", "sample_")   # the test-photo ready hand first, then other ready hands
DEFAULT_SAMPLE = "sample_05_013tiles.jpg"

st.set_page_config(page_title="TileScore · mahjong scoring", page_icon="🀄", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {padding-top: 3rem; padding-bottom: 2rem; max-width: 1650px;}
h1 {font-size: 2rem !important; padding: 0 0 .1rem !important; margin-bottom: 0 !important;}
.tagline {font-size: 1.05rem; opacity: .8; margin: .1rem 0 .5rem;}
.panel-h {font-weight: 700; font-size: 1.02rem; margin: .1rem 0 .1rem;}
.panel-s {font-size: .8rem; opacity: .65; margin: -.1rem 0 .4rem;}
.scorecard {border-left: 6px solid var(--a); border-radius: .6rem; padding: .8rem 1rem .85rem;
            background: color-mix(in srgb, var(--a) 10%, transparent); margin-bottom: .8rem;}
.scorecard .h {font-size: 1.9rem; font-weight: 700; line-height: 1.2;}
.scorecard .d {font-size: 1.05rem; opacity: .9; margin-top: .3rem;}
.chip {display: inline-block; padding: .12rem .6rem; margin: .35rem .3rem 0 0; border-radius: 1rem;
       font-size: .98rem; background: color-mix(in srgb, var(--a) 18%, transparent);}
.whatif {margin-top: .5rem; display: grid; grid-template-columns: auto 1fr; gap: .25rem .7rem; align-items: center;}
.whatif .w {font-size: 1.7rem; line-height: 1;} .whatif .v {font-size: 1.15rem; font-weight: 600;}
.whatif .v small {font-weight: 400; opacity: .75;}
.suit {margin: .45rem 0 .2rem; font-weight: 600; font-size: 1rem;}
.tiles {display: flex; flex-wrap: wrap; gap: .35rem;}
.tile {display: flex; flex-direction: column; align-items: center; min-width: 3rem; padding: .2rem .3rem .3rem;
       border-radius: .45rem; border: 2px solid var(--c); background: rgba(127,127,127,.06);}
.tile .g {font-size: 2.4rem; line-height: 1.15;}
.tile .c {font-family: ui-monospace, monospace; font-size: 1rem; font-weight: 600; color: var(--c);}
.tile .n {font-size: .82rem; opacity: .8;}
.tile.low {border-style: dashed; opacity: .85;}
.tile img {height: 3.2rem; border-radius: .25rem;}
.aside {margin-top: .8rem; padding: .5rem .6rem .6rem; border-radius: .5rem; border: 2px dashed #b0b0b0;}
.aside .t {font-weight: 600; font-size: .95rem; margin-bottom: .35rem;}
.stats {font-size: 1rem; margin: .2rem 0 .1rem;} .stats b {font-size: 1.15rem;}
.stats span {margin-right: 1.3rem; white-space: nowrap;}
.inv {display: grid; grid-template-columns: repeat(9, minmax(2.6rem, 1fr)); gap: .3rem; margin-bottom: .5rem;}
.inv div {text-align: center; border-radius: .35rem; padding: .15rem 0; font-size: .78rem;
          background: rgba(127,127,127,.08); border: 1px solid rgba(127,127,127,.25);}
.inv .g {font-size: 1.45rem; display: block; line-height: 1.2;}
.inv .over {border: 2px solid #dc3c3d;} .inv .zero {opacity: .45;}
.legend span {display: inline-block; margin-right: .9rem; font-size: .9rem;}
.legend i {display: inline-block; width: .8rem; height: .8rem; border-radius: .2rem; margin-right: .3rem;
           vertical-align: -1px;}
.cards {display: flex; flex-wrap: wrap; gap: .6rem;}
.card {display: flex; gap: .6rem; align-items: center; padding: .45rem .6rem; border-radius: .5rem;
       border: 2px solid rgba(255,196,0,.9); background: rgba(255,196,0,.08);}
.card img {height: 4.4rem; border-radius: .3rem;}
.card table {border-collapse: collapse; font-size: .92rem;}
.card td {padding: .05rem .35rem; border: none;} .card td.m {opacity: .7;}
.card .ok {color: #0a8a1f; font-weight: 700;} .card .bad {color: #c81e2d;}
.verdict {font-weight: 600; font-size: .98rem; margin: -.2rem 0 .5rem;}
.photo-id {font-size: .95rem; opacity: .8; margin-top: .35rem;}
[data-testid="stMetricValue"] {font-size: 2.2rem;}
[data-testid="stImageContainer"] {align-items: center;}
[data-testid="stImageContainer"] img {max-height: 62vh; width: auto !important; max-width: 100%; object-fit: contain;}
@media (max-height: 800px) {   /* 720p projectors and small laptops */
  html {font-size: 15px;}
  .scorecard .h {font-size: 1.55rem;} .scorecard .d {font-size: .98rem;}
  [data-testid="stMetricValue"] {font-size: 1.8rem;}
  [data-testid="stImageContainer"] img {max-height: 52vh;}
}
@media (max-width: 640px) {
  .block-container {padding-left: .8rem; padding-right: .8rem;}
  .tile {min-width: 2.5rem;} .tile .g {font-size: 1.65rem;}
  .inv {grid-template-columns: repeat(5, 1fr);}
  .scorecard .h {font-size: 1.35rem;} [data-testid="stMetricValue"] {font-size: 1.4rem;}
}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- model + inference helpers
@st.cache_resource(show_spinner=False)
def get_pipeline():
    return mp.Pipeline()


@st.cache_resource(show_spinner=False)
def warm(detector, classifier):
    pipe = get_pipeline()
    pipe.detector(detector)
    pipe.classifier(classifier)
    pipe.run(Image.new("RGB", (640, 480), (200, 200, 200)), detector, classifier)  # CUDA warm-up: detector
    if classifier != "none":   # a blank photo has no tiles, so warm the classifier on dummy crops too
        for k in (1, 8, 20):
            mp.classify(pipe.classifier(classifier), classifier, [Image.new("RGB", (120, 160), (230, 230, 230))] * k)
    return True


@st.cache_resource(show_spinner="Loading all four models into memory (once per server start, ~10–30 s)…")
def warm_all():
    for d in mp.DETECTORS:
        for c in mp.CLASSIFIERS:
            warm(d, c)
    return True


prepare = mp.prepare


# cache_resource, not cache_data: results are kept as live objects instead of being pickled. Pickling breaks when
# Streamlit hot-reloads core/pipeline.py while the cached models still return the old module's Result class.
# Nothing downstream mutates a result, so sharing the cached object is safe.
@st.cache_resource(show_spinner=False, max_entries=96)
def run_cached(img_bytes: bytes, detector, classifier, conf, dedup):
    img = prepare(Image.open(io.BytesIO(img_bytes)))
    res = get_pipeline().run(img, detector, classifier, conf, dedup)
    if mp.device_name() == "cuda":   # the first call per tile count pays GPU kernel set-up; report a warm timing
        res = get_pipeline().run(img, detector, classifier, conf, dedup)
    return img, res


@st.cache_resource(show_spinner=False)
def test_set():
    """Answer key for the 214 test photos: {file name: [(box xyxy, Tenhou code), ...]}. Empty if data/ is missing."""
    f = TEST_DIR / "_annotations.coco.json"
    if not f.exists():
        return {}
    js = json.loads(f.read_text())
    cid = {int(k): v for k, v in mp._CLASS_MAP["coco_category_id_to_label"].items()}
    names = {im["id"]: im["file_name"] for im in js["images"]}
    gt = {n: [] for n in names.values()}
    for a in js["annotations"]:
        if a["category_id"] in cid:
            x, y, w, h = a["bbox"]
            gt[names[a["image_id"]]].append(((x, y, x + w, y + h), mc.TENHOU_CODES[cid[a["category_id"]]]))
    return {n: g for n, g in gt.items() if g and (TEST_DIR / n).exists()}


def score(res: mp.Result, low_thr, rules_kw):
    """Score the hand; see core.hand_analysis.score_tiles. Returns (report, set-aside tiles)."""
    return score_tiles(res.tiles, low_thr, **rules_kw)


def what_if(rep, codes, rules_kw, n_aside):
    """For a ready (13-tile) hand: what each winning tile would be worth. Returns [(code, html)]."""
    if rep.status != "ready":
        return []
    kw = dict(rules_kw)
    flowers = kw.pop("flowers")
    flowers = n_aside if flowers is None else flowers
    out = []
    for w in rep.waits:
        r = analyse(list(codes) + [w], **kw, flowers=flowers)
        if r.status == "win":
            v = (f"{r.points:,} points <small>({r.han} han {r.fu} fu)</small>" if r.rules == "riichi"
                 else f"{r.fan} fan <small>({r.points} points in total)</small>")
        elif r.status == "win_no_yaku":
            v = "no scoring pattern <small>(declare riichi or self-draw)</small>" if r.rules == "riichi" \
                else f"<small>{r.headline.lower()}</small>"
        else:
            v = f"<small>{r.headline}</small>"
        out.append((w, v))
    return out


@st.cache_data(ttl=10, show_spinner=False)
def api_up() -> bool:
    """Is the FastAPI service (serve.py) answering? Checked at most every 10 s."""
    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=0.5) as r:
            return r.status == 200
    except OSError:
        return False


def img_key(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()[:12]


# ---------------------------------------------------------------- drawing helpers
def b64png(im: Image.Image) -> str:
    buf = io.BytesIO(); im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def crop_thumb(img: Image.Image, box, h=96) -> str:
    c = mc.crop_tile(img, box)
    c.thumbnail((h * 2, h))
    return b64png(c)


def dashed_rect(d: ImageDraw.ImageDraw, box, color, width, dash=14):
    x0, y0, x1, y1 = box
    for a, b, horiz in (((x0, y0), (x1, y0), True), ((x0, y1), (x1, y1), True),
                        ((x0, y0), (x0, y1), False), ((x1, y0), (x1, y1), False)):
        L = (b[0] - a[0]) if horiz else (b[1] - a[1])
        for s in np.arange(0, L, 2 * dash):
            e = min(s + dash, L)
            d.line(((a[0] + s, a[1]), (a[0] + e, a[1])) if horiz else ((a[0], a[1] + s), (a[0], a[1] + e)),
                   fill=color, width=width)


def overlay(vis: Image.Image, img: Image.Image, solid=(), dashed=(), color=HILITE):
    """Extra highlight boxes on an annotated image: solid = stand-out tiles, dashed white = missed tiles."""
    s = vis.width / img.width
    out = vis.copy(); d = ImageDraw.Draw(out)
    w = max(4, round(vis.width / 160))
    for b in solid:
        x0, y0, x1, y1 = (v * s for v in b)
        d.rectangle((x0 - w, y0 - w, x1 + w, y1 + w), outline=color, width=w)
    for b in dashed:
        dashed_rect(d, tuple(v * s for v in b), MISSED, w)
        dashed_rect(d, tuple(v * s + 1 for v in b), (0, 0, 0), max(1, w // 3))
    return out


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1]); x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def match(ta, tb, thr=0.5):
    """Greedy one-to-one IoU matching of two tile lists. Returns {index in ta: index in tb}."""
    pairs = sorted(((iou(a.box, b.box), i, j) for i, a in enumerate(ta) for j, b in enumerate(tb)), reverse=True)
    out, used = {}, set()
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in out and j not in used:
            out[i] = j; used.add(j)
    return out


def grade(tiles, gt, thr=0.5):
    """Answer-key grading with the Task 1 protocol: predictions in descending detector score are greedily matched to
    unused ground-truth boxes at IoU >= 0.5. Returns (status per prediction, gt index per prediction or -1,
    missed gt indices, tile accuracy = correct / ground-truth tiles)."""
    order = sorted(range(len(tiles)), key=lambda i: -tiles[i].det_score)
    gi = [-1] * len(tiles); used = set()
    for i in order:
        best, bj = thr, -1
        for j, (box, _) in enumerate(gt):
            if j not in used:
                v = iou(tiles[i].box, box)
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            gi[i] = bj; used.add(bj)
    status = ["false alarm" if g < 0 else "correct" if tiles[i].code == gt[g][1] else "wrong"
              for i, g in enumerate(gi)]
    missed = [j for j in range(len(gt)) if j not in used]
    return status, gi, missed, (status.count("correct") / len(gt) if gt else float("nan"))


# ---------------------------------------------------------------- rendering helpers
def sample_key(p: Path):
    return next(i for i, pre in enumerate(SAMPLE_ORDER) if p.name.startswith(pre)), p.name


def sample_label(name: str) -> str:
    n = int(re.search(r"(\d+)tiles", name)[1])
    if name == DEFAULT_SAMPLE:
        return f"⏳ Ready hand · test photo · {n} tiles"
    if name.startswith("ready_train_"):
        return f"⏳ Ready hand · training photo {name.split('_')[2]} · {n} tiles"
    return f"Photo #{int(name.split('_')[1])} · {n} tile{'s' if n > 1 else ''}"


def scorecard_html(rep, whatif=()) -> str:
    color, icon = STATUS_STYLE[rep.status]
    chips = "".join(f'<span class="chip">{y}</span>' for y in rep.yaku)
    if whatif:
        rows = "".join(f'<span class="w">{GLYPH[mc.CODE_TO_IDX[w]]}</span><span class="v">wins on {w} → {v}</span>'
                       for w, v in whatif)
        extra = f'<div class="whatif">{rows}</div>'
    else:
        extra = "".join(f'<span class="chip">wait {w} {GLYPH[mc.CODE_TO_IDX[w]]}</span>' for w in rep.waits)
    return (f'<div class="scorecard" style="--a:{color}"><div class="h">{icon} {rep.headline}</div>'
            f'<div class="d">{rep.detail}</div>{chips}{extra}</div>')


def tiles_html(tiles, low_thr: float) -> str:
    parts = []
    for suit in "mpsz":
        ts = sorted([t for t in tiles if t.code[1] == suit], key=lambda t: t.label)
        if not ts:
            continue
        chips = "".join(
            f'<div class="tile{" low" if t.prob < low_thr else ""}" style="--c:{HEX[suit]}" '
            f'title="{t.name} · {t.prob:.0%}"><span class="g">{GLYPH[t.label]}</span>'
            f'<span class="c">{t.code}</span><span class="n">{t.prob:.0%}</span></div>' for t in ts)
        parts.append(f'<div class="suit" style="color:{HEX[suit]}">{mp.SUIT_NAMES[suit]} · {len(ts)}</div>'
                     f'<div class="tiles">{chips}</div>')
    return "".join(parts)


def aside_html(img, tiles, rules) -> str:
    """Set-aside tiles shown as the real photo crops: the model's label would be misleading here."""
    chips = "".join(
        f'<div class="tile low" style="--c:#8a8a8a" title="model guess {t.code} at {t.prob:.0%}">'
        f'<img src="data:image/png;base64,{crop_thumb(img, t.box)}"/>'
        f'<span class="n">guess {t.code} · {t.prob:.0%}</span></div>' for t in tiles)
    why = "counted as flower tiles" if rules == "chinese" else "not scored"
    return (f'<div class="aside"><div class="t">⚠️ Set aside · {len(tiles)} uncertain '
            f'tile{"s" if len(tiles) > 1 else ""} ({why}; flower/season tiles are not among the 34 trained types)'
            f'</div><div class="tiles">{chips}</div></div>')


def inventory_html(counts) -> str:
    rows = []
    for start, end in ((0, 9), (9, 18), (18, 27), (27, 34)):
        cells = "".join(
            f'<div class="{"over" if counts[i] > 4 else "zero" if counts[i] == 0 else ""}">'
            f'<span class="g">{GLYPH[i]}</span>{counts[i]}/4</div>' for i in range(start, end))
        rows.append(f'<div class="inv">{cells}</div>')
    return "".join(rows)


def legend(extra=""):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{HEX[s]}"></i>{mp.SUIT_NAMES[s]}</span>' for s in "mpsz") + extra + "</div>"


SWATCH = '<span><i style="background:rgb{}"></i>{}</span>'
MISSED_LEGEND = '<span><i style="border:2px dashed #888;background:transparent"></i>{}</span>'


def tiles_df(res: mp.Result, classifier) -> pd.DataFrame:
    rows = [{"#": i, "tile": t.code, "name": t.name, "confidence": t.prob,
             "detector says": mc.TENHOU_CODES[t.det_label], "detector score": t.det_score, "agree": t.agree,
             "x0": round(t.box[0]), "y0": round(t.box[1]), "x1": round(t.box[2]), "y1": round(t.box[3])}
            for i, t in enumerate(res.tiles, 1)]
    df = pd.DataFrame(rows)
    if classifier == "none" and not df.empty:
        df = df.drop(columns=["detector says", "agree"])
    return df


def verdict_short(rep) -> str:
    return f"{STATUS_STYLE[rep.status][1]} {rep.headline}"


def panel(title, sub=None):
    st.markdown(f'<div class="panel-h">{title}</div>' + (f'<div class="panel-s">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


# ---------------------------------------------------------------- shared settings (sidebar)
warm_all()   # every model is preloaded, so switching models or comparing never pauses

with st.sidebar:
    st.markdown("### ⚙️ Detection settings")
    st.caption("**Apply to both tabs.** Everything else is set inside each tab.")
    conf = st.slider("Detection confidence", 0.05, 0.90, 0.25, 0.05,
                     help="0.25 is the operating point used in every evaluation.")
    dedup = st.toggle("Merge duplicate boxes", True,
                      help="Class-agnostic NMS: one box per physical tile even if the detector proposed two labels.")
    low_thr = st.slider("Flag tiles below confidence", 0.0, 1.0, 0.6, 0.05,
                        help="Flagged tiles are drawn dashed and should be confirmed by a person.")
    show_conf = st.toggle("Show confidence on image", True)
    if mp.device_name() == "cuda":
        import torch
        st.caption(f"🟢 GPU: {torch.cuda.get_device_name(0)}")
    else:
        st.caption("🟡 Running on CPU: expect a few seconds per photo")

    st.markdown("### 🔌 API")
    st.caption("The same pipeline as a web service: `POST /read` with a photo returns the hand, tiles, "
               "score, timings and model versions.")
    st.link_button("Open the API docs", f"{API_URL}/docs", icon="📄", width="stretch")
    if api_up():
        st.caption(f"🟢 Running at {API_URL}")
    else:
        st.caption("⚪ Not running. Start it with `uv run uvicorn serve:app --port 8000`")

st.title("🀄 TileScore")
st.markdown('<div class="tagline">Snap the tiles, get the score: an automatic mahjong scoring assistant for '
            'players, clubs and smart tables.</div>', unsafe_allow_html=True)

tab_score, tab_compare = st.tabs(["🀄 Score a hand", "⚖️ Compare models"])

samples = sorted(SAMPLES.glob("sample_*.jpg"), key=sample_key) + sorted(SAMPLES.glob("ready_train_*.jpg"))
samples = sorted(samples, key=sample_key)
sample_names = [p.name for p in samples]


def random_sample():
    cur = st.session_state.get("sample_pick")
    st.session_state["sample_pick"] = random.choice([n for n in sample_names if n != cur] or sample_names)


# ================================================================ SCORE A HAND
with tab_score:
    c_set, c_img, c_res = st.columns([1.25, 2.05, 1.75], gap="medium")

    # ---- settings panel (this tab only)
    with c_set:
        with st.container(border=True):
            panel("📷 Photo")
            src = st.segmented_control("Image source", ["📁 Sample", "⬆️ Upload", "📷 Camera"], default="📁 Sample",
                                       key="src", label_visibility="collapsed") or "📁 Sample"
            img_bytes, label = None, None
            if src == "📁 Sample":
                if samples:
                    if st.session_state.get("sample_pick") not in sample_names:
                        st.session_state["sample_pick"] = DEFAULT_SAMPLE if DEFAULT_SAMPLE in sample_names \
                            else sample_names[0]
                    pick = st.selectbox("Sample photo", options=sample_names, format_func=sample_label,
                                        key="sample_pick", label_visibility="collapsed",
                                        help="Photos of the tile set the models were trained on "
                                             "(credits in samples/CREDITS.md).")
                    st.button("🎲 Random sample", on_click=random_sample, width="stretch")
                    img_bytes, label = (SAMPLES / pick).read_bytes(), pick
                else:
                    st.info("No sample photos found in samples/.")
            elif src == "⬆️ Upload":
                up = st.file_uploader("Upload a photo of one player's hand", type=["jpg", "jpeg", "png", "webp"],
                                      label_visibility="collapsed")
                if up:
                    img_bytes, label = up.getvalue(), up.name

            panel("🤖 Models")
            preset = st.segmented_control("Models", list(PRESETS), default="🏆 Best", key="preset",
                                          label_visibility="collapsed") or "🏆 Best"
            if PRESETS[preset]:
                detector, classifier = PRESETS[preset]
                st.caption(f"{mp.DETECTORS[detector]} finds the tiles · {mp.CLASSIFIERS[classifier]} names them")
            else:
                detector = st.selectbox("Detector (Task 1)", list(mp.DETECTORS), index=1,
                                        format_func=mp.DETECTORS.get)
                classifier = st.selectbox("Classifier (Task 2)", list(mp.CLASSIFIERS), index=2,
                                          format_func=mp.CLASSIFIERS.get)

            panel("🀄 Scoring rules")
            rule_opts = list(RULES) if cn.AVAILABLE else ["riichi"]
            rules = st.segmented_control("Rules", rule_opts, format_func=RULE_LABEL.get, default="riichi",
                                         key="rules", label_visibility="collapsed") or "riichi"
            if not cn.AVAILABLE:
                st.caption("Chinese Official: run `uv sync --extra chinese`, then restart.")
            won = st.segmented_control("Won by", ["Self-draw", "Discard"], default="Self-draw", key="won") \
                or "Self-draw"
            tsumo = won == "Self-draw"
            w1, w2 = st.columns(2)
            seat = w1.selectbox("Seat wind", list(WINDS), index=0)
            rnd = w2.selectbox("Round wind", list(WINDS), index=0)
            riichi, flowers = False, None
            if rules == "riichi":
                riichi = st.checkbox("Riichi declared")
            else:
                flowers = st.number_input("Flower tiles", 0, 8, value=None, placeholder="Auto: set-aside tiles",
                                          help="Flower and season tiles are not among the 34 trained types, so the "
                                               "app sets them aside as uncertain. Auto counts those as flowers.")
            st.caption(("Riichi" if rules == "riichi" else "Chinese Official: 8 fan minimum") +
                       ". Winds only count with three of a wind tile. Closed hand assumed.")
            rules_kw = dict(seat=seat, rnd=rnd, tsumo=tsumo, riichi=riichi, rules=rules, flowers=flowers)

    if src == "📷 Camera":
        with c_img:
            cam = st.camera_input("Photograph the hand: face-up, roughly top-down, good light")
            if cam:
                img_bytes, label = cam.getvalue(), "camera.jpg"

    # ---- result
    if not img_bytes:
        with c_res:
            st.info("Pick a sample, upload a photo or take one with the camera.")
    else:
        img, res = run_cached(img_bytes, detector, classifier, conf, dedup)
        rep, set_aside = score(res, low_thr, rules_kw)
        aside_ids = {id(t) for t in set_aside}
        scored = [t for t in res.tiles if id(t) not in aside_ids]
        n = len(res.tiles)
        low = sum(t.prob < low_thr for t in scored)
        dis = sum(not t.agree for t in res.tiles) if classifier != "none" else 0
        vis = mp.draw(img, res, show_conf=show_conf)
        with c_img:
            st.image(vis, width="stretch")
            tiles_txt = f"<b>{len(scored)}</b> / {n} tiles scored" if set_aside else f"<b>{n}</b> tiles read"
            st.markdown(f'<div class="stats"><span>{tiles_txt}</span>'
                        f'<span><b>{low + len(set_aside)}</b> to check by eye</span>'
                        f'<span><b>{res.timings_ms["total"]:.0f}</b> ms</span></div>', unsafe_allow_html=True)
            st.markdown(legend(), unsafe_allow_html=True)
            if dis:
                st.caption(f"Thin outline = {dis} tile(s) where the classifier overruled the detector's own label.")
        with c_res:
            if n == 0:
                st.warning("No tiles detected. Try lowering the detection confidence (sidebar), or a closer, "
                           "better-lit photo.")
            else:
                st.markdown(scorecard_html(rep, what_if(rep, [t.code for t in scored], rules_kw, len(set_aside))),
                            unsafe_allow_html=True)
                st.markdown(tiles_html(scored, low_thr), unsafe_allow_html=True)
                if set_aside:
                    st.markdown(aside_html(img, set_aside, rules), unsafe_allow_html=True)
                if low:
                    st.caption(f"Dashed tiles are below {low_thr:.0%} confidence: confirm them before trusting "
                               "the score.")

        df = tiles_df(res, classifier)
        e1, e2 = st.columns(2)
        with e1.expander(f"Per-tile details and downloads ({n} tiles)", expanded=True):
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"confidence": st.column_config.ProgressColumn(
                             "confidence", min_value=0, max_value=1, format="%.2f"),
                             "detector score": st.column_config.NumberColumn(format="%.2f")})
            d1, d2, d3 = st.columns(3)
            buf = io.BytesIO(); vis.save(buf, format="PNG")
            stem = Path(label or "image").stem
            d1.download_button("⬇️ Image", buf.getvalue(), f"{stem}_tiles.png", "image/png", width="stretch")
            d2.download_button("⬇️ CSV", df.to_csv(index=False), f"{stem}_tiles.csv", "text/csv", width="stretch")
            d3.download_button("⬇️ JSON", json.dumps({
                "image": label, "detector": detector, "classifier": classifier,
                "model_versions": mp.model_versions(detector, classifier), "conf": conf, "hand": res.hand,
                "score": {"rules": rules, "status": rep.status, "set_aside_tiles": [t.code for t in set_aside],
                          "headline": rep.headline, "points": rep.points, "han": rep.han, "fu": rep.fu,
                          "fan": rep.fan, "yaku": rep.yaku, "waits": rep.waits,
                          "settings": {"seat": seat, "round": rnd, "tsumo": tsumo, "riichi": riichi,
                                       "flowers": flowers}},
                "tiles": df.to_dict("records"), "timings_ms": res.timings_ms}, indent=2, default=float),
                f"{stem}_tiles.json", "application/json", width="stretch")
        with e2.expander("Tile inventory / full-set check", expanded=True):
            st.caption("Copies of each tile in the photo. A complete set has 4 of every tile (136 in total); "
                       "red = more than 4, which means a misread.")
            st.markdown(inventory_html(rep.counts), unsafe_allow_html=True)
            missing = sum(rep.missing_for_full_set.values())
            st.caption(f"{int(rep.counts.sum())}/136 tiles present · {missing} missing for a complete set.")


# ================================================================ COMPARE MODELS
COMPARE_MODES = ["🔍 Task 1 · two detectors", "🏷️ Task 2 · two classifiers", "🧩 Full run · all 6 pipelines"]
GT = test_set()
test_files = sorted(GT)


def random_test_photo():
    cur = st.session_state.get("cmp_test")
    st.session_state["cmp_test"] = random.choice([f for f in test_files if f != cur] or test_files)


with tab_compare:
    # ---- control bar (this tab only)
    with st.container(border=True):
        # row 1: which comparison, and the rules its verdicts use
        a1, a2 = st.columns([3.2, 1], gap="large")
        with a1:
            panel("⚖️ Comparison")
            mode = st.segmented_control("Comparison", COMPARE_MODES, default=COMPARE_MODES[0], key="cmp_mode",
                                        label_visibility="collapsed") or COMPARE_MODES[0]
        with a2:
            panel("🀄 Verdict rules")
            c_rules = st.segmented_control("Verdict rules", list(RULES) if cn.AVAILABLE else ["riichi"],
                                           format_func=RULE_LABEL.get, default="riichi", key="cmp_rules",
                                           label_visibility="collapsed") or "riichi"
        # row 2: which photo
        p1, p2, p3 = st.columns([1.6, 1.1, 1.5], gap="large", vertical_alignment="bottom")
        with p1:
            panel("📷 Photo")
            src_opts = (["🎲 Test photo"] if test_files else []) + ["⬆️ Upload"]
            csrc = st.segmented_control("Photo", src_opts, default=src_opts[0], key="cmp_src",
                                        label_visibility="collapsed") or src_opts[0]
        with p2:
            if csrc == "🎲 Test photo":
                if st.session_state.get("cmp_test") not in test_files:
                    random_test_photo()
                st.button("🎲 Random test photo", on_click=random_test_photo, width="stretch",
                          help=f"Draw one of the {len(test_files)} labelled test photos")
            else:
                cmp_up = st.file_uploader("Upload a photo to compare the models on",
                                          type=["jpg", "jpeg", "png", "webp"], key="cmp_upload",
                                          label_visibility="collapsed")
        with p3:
            if mode == COMPARE_MODES[1]:
                k_det = st.segmented_control("Boxes from (same boxes for both classifiers)", list(mp.DETECTORS),
                                             format_func=mp.DETECTORS.get, default="rfdetr_small",
                                             key="cmp_det") or "rfdetr_small"

    cmp_kw = dict(seat="East", rnd="East", tsumo=True, riichi=False, rules=c_rules, flowers=None)
    gt = None
    if csrc == "🎲 Test photo":
        tf = st.session_state["cmp_test"]
        b = (TEST_DIR / tf).read_bytes()
        gt = GT[tf]
        st.markdown(f'<div class="photo-id">Test photo <b>{tf.split("_")[0]}</b> · {len(gt)} tiles in the answer '
                    f'key · never used in training</div>', unsafe_allow_html=True)
    else:
        b = cmp_up.getvalue() if cmp_up else None
        if b:
            st.markdown(f'<div class="photo-id">Your photo <b>{cmp_up.name}</b> · no answer key, so this shows where '
                        'the models <b>agree and disagree</b>, not which one is right</div>', unsafe_allow_html=True)
    if not b:
        st.info("Upload a photo above, or switch to 🎲 Test photo.")
    else:
        keyed = gt is not None
        st.caption(f"Verdicts use {RULES[c_rules]} rules, self-draw, East seat and round. "
                   "Detection thresholds come from the sidebar.")

        # ---- Task 1: detectors, each with its own label
        if mode == COMPARE_MODES[0]:
            (da, db) = list(mp.DETECTORS)
            img, ra = run_cached(b, da, "none", conf, dedup)
            _, rb = run_cached(b, db, "none", conf, dedup)
            if keyed:
                ga, gb_ = grade(ra.tiles, gt), grade(rb.tiles, gt)
                st.markdown(f"#### Answer key: {len(gt)} tiles · {mp.DETECTORS[da]} names **{ga[0].count('correct')}** "
                            f"correctly ({ga[3]:.0%}) · {mp.DETECTORS[db]} names **{gb_[0].count('correct')}** "
                            f"correctly ({gb_[3]:.0%})")
            else:
                mab = match(ra.tiles, rb.tiles)
                mba = {j: i for i, j in mab.items()}
                only_a = [t for i, t in enumerate(ra.tiles) if i not in mab]
                only_b = [t for j, t in enumerate(rb.tiles) if j not in mba]
                same = sum(ra.tiles[i].label == rb.tiles[j].label for i, j in mab.items())
                st.markdown(f"#### Both found **{len(mab)}** tiles · same name on **{same}** · only "
                            f"{mp.DETECTORS[da]}: **{len(only_a)}** · only {mp.DETECTORS[db]}: **{len(only_b)}**")
            cols = st.columns(2, gap="large")
            for k_, (col, name, r) in enumerate(((cols[0], da, ra), (cols[1], db, rb))):
                with col:
                    st.markdown(f"##### {mp.DETECTORS[name]}")
                    m = st.columns(3)
                    if keyed:
                        g = (ga, gb_)[k_]
                        m[0].metric("Tiles found", f"{len(gt) - len(g[2])} / {len(gt)}")
                        m[1].metric("Named correctly", f"{g[3]:.0%}")
                        solid = [r.tiles[i].box for i, s in enumerate(g[0]) if s != "correct"]
                        dashed = [gt[j][0] for j in g[2]]
                        color = WRONG
                    else:
                        m[0].metric("Tiles found", len(r.tiles))
                        m[1].metric("Mean confidence", f"{np.mean([t.det_score for t in r.tiles]):.0%}" if r.tiles else "–")
                        mine, theirs = (only_a, only_b) if k_ == 0 else (only_b, only_a)
                        solid, dashed, color = [t.box for t in mine], [t.box for t in theirs], HILITE
                    m[2].metric("Detect time", f"{r.timings_ms['detect']:.0f} ms")
                    st.image(overlay(mp.draw(img, r, show_conf=show_conf), img, solid=solid, dashed=dashed,
                                     color=color), width="stretch")
            st.markdown(legend(SWATCH.format(WRONG, "wrong label or false alarm") + MISSED_LEGEND.format("missed tile")
                               if keyed else SWATCH.format(HILITE, "found only by this detector")
                               + MISSED_LEGEND.format("found only by the other one")), unsafe_allow_html=True)

        # ---- Task 2: classifiers on the same boxes
        elif mode == COMPARE_MODES[1]:
            img, r0 = run_cached(b, k_det, "none", conf, dedup)
            _, r1 = run_cached(b, k_det, "resnet50", conf, dedup)
            _, r2 = run_cached(b, k_det, "dinov2", conf, dedup)
            n = len(r1.tiles)
            dis = [i for i in range(n) if r1.tiles[i].label != r2.tiles[i].label]
            if keyed:
                st1, gi, _, _ = grade(r1.tiles, gt)
                st2, _, _, _ = grade(r2.tiles, gt)
                matched = [i for i in range(n) if gi[i] >= 0]
                c1n = sum(st1[i] == "correct" for i in matched); c2n = sum(st2[i] == "correct" for i in matched)
                st.markdown(f"#### Same **{len(matched)}** matched tiles from {mp.DETECTORS[k_det]} · "
                            f"ResNet-50 names **{c1n}** correctly · DINOv2 names **{c2n}** correctly")
            else:
                st.markdown(f"#### Same **{n}** tiles from {mp.DETECTORS[k_det]} · ResNet-50 and DINOv2 agree on "
                            f"**{n - len(dis)}** · disagree on **{len(dis)}**")
            cols = st.columns(2, gap="large")
            for col, name, r, stt in ((cols[0], "resnet50", r1, st1 if keyed else None),
                                      (cols[1], "dinov2", r2, st2 if keyed else None)):
                with col:
                    st.markdown(f"##### {mp.CLASSIFIERS[name]}")
                    rp, _ = score(r, low_thr, cmp_kw)
                    m = st.columns(3)
                    if keyed:
                        m[0].metric("Named correctly", f"{sum(stt[i] == 'correct' for i in matched)} / {len(matched)}")
                    else:
                        m[0].metric("Mean confidence", f"{np.mean([t.prob for t in r.tiles]):.0%}" if n else "–")
                    m[1].metric("To check by eye", sum(t.prob < low_thr for t in r.tiles))
                    m[2].metric("Classify time", f"{r.timings_ms['classify']:.0f} ms")
                    st.markdown(f'<div class="verdict">{verdict_short(rp)}</div>', unsafe_allow_html=True)
                    solid = ([r.tiles[i].box for i in matched if stt[i] == "wrong"] if keyed
                             else [r.tiles[i].box for i in dis])
                    st.image(overlay(mp.draw(img, r, show_conf=show_conf), img, solid=solid,
                                     color=WRONG if keyed else HILITE), width="stretch")
            st.markdown(legend(SWATCH.format(WRONG, "wrong label") if keyed
                               else SWATCH.format(HILITE, "the two classifiers disagree")), unsafe_allow_html=True)
            show = [i for i in range(n) if i in dis or (keyed and gi[i] >= 0 and
                                                       "wrong" in (st1[i], st2[i]))]
            if show:
                st.markdown("##### Tiles that need a second look (the actual crops each classifier saw)")
                cards = []
                for i in show:
                    t0, t1, t2 = r0.tiles[i], r1.tiles[i], r2.tiles[i]
                    ans = gt[gi[i]][1] if keyed and gi[i] >= 0 else None
                    def row(nm, t):
                        cls = "" if ans is None else ("ok" if t.code == ans else "bad")
                        mark = "" if ans is None else (" ✓" if t.code == ans else " ✗")
                        return (f'<tr><td class="m">{nm}</td><td class="{cls}">{GLYPH[t.label]} {t.code}{mark}</td>'
                                f'<td>{t.prob:.0%}</td></tr>')
                    key_row = (f'<tr><td class="m">Answer</td><td class="ok">{GLYPH[mc.CODE_TO_IDX[ans]]} {ans}</td>'
                               f'<td></td></tr>') if ans else ""
                    cards.append(f'<div class="card"><img src="data:image/png;base64,{crop_thumb(img, t1.box)}"/>'
                                 f'<table>{row("Detector", t0)}{row("ResNet-50", t1)}{row("DINOv2", t2)}{key_row}'
                                 f'</table></div>')
                st.markdown(f'<div class="cards">{"".join(cards)}</div>', unsafe_allow_html=True)
            if n:
                st.markdown("##### Confidence per tile: ResNet-50 vs DINOv2")
                if keyed:
                    cat = lambda i: ("not in answer key" if gi[i] < 0 else
                                     {(True, True): "both right", (True, False): "only ResNet-50 right",
                                      (False, True): "only DINOv2 right", (False, False): "both wrong"}[
                                         (st1[i] == "correct", st2[i] == "correct")])
                    dom = ["both right", "only DINOv2 right", "only ResNet-50 right", "both wrong", "not in answer key"]
                    rng = ["#3a7be8", "#0aac23", "#e8833a", "#dc3c3d", "#bbbbbb"]
                else:
                    cat = lambda i: "disagree" if i in dis else "agree"
                    dom, rng = ["agree", "disagree"], ["#3a7be8", "#f2a600"]
                sc = pd.DataFrame([{"ResNet-50": r1.tiles[i].prob, "DINOv2": r2.tiles[i].prob, "tiles": cat(i),
                                    "label": f"{r1.tiles[i].code} / {r2.tiles[i].code}"} for i in range(n)])
                diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                    strokeDash=[4, 4], color="#999").encode(x="x:Q", y="y:Q")
                pts = (alt.Chart(sc).mark_circle(size=150, opacity=.85)
                       .encode(x=alt.X("ResNet-50:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                               y=alt.Y("DINOv2:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                               color=alt.Color("tiles:N", scale=alt.Scale(domain=dom, range=rng),
                                               legend=alt.Legend(orient="right", title=None)),
                               tooltip=["label", alt.Tooltip("ResNet-50:Q", format=".0%"),
                                        alt.Tooltip("DINOv2:Q", format=".0%")]))
                st.altair_chart((diag + pts).properties(height=330), width="stretch")
                st.caption("Points above the dashed line: DINOv2 is more confident than ResNet-50 on that tile.")

        # ---- Full run: all six pipelines
        else:
            combos = [(d, c) for d in mp.DETECTORS for c in mp.CLASSIFIERS]
            runs = {}
            for d, c in combos:
                img, r = run_cached(b, d, c, conf, dedup)
                runs[(d, c)] = (r, score(r, low_thr, cmp_kw)[0])
            name = lambda d, c: f"{mp.DETECTORS[d]} + {mp.CLASSIFIERS[c] if c != 'none' else 'own label'}"
            order = [name(*k) for k in combos]
            if keyed:   # columns = answer-key tiles in reading order
                ref_codes = [code for _, code in gt]
                h_med = np.median([bx[3] - bx[1] for bx, _ in gt])
                ref_order = sorted(range(len(gt)), key=lambda j: (round(((gt[j][0][1] + gt[j][0][3]) / 2) / max(h_med, 1)),
                                                                  gt[j][0][0]))
                cells, grades = {}, {}
                for k, (r, _) in runs.items():
                    stt, gi, missed, acc = grade(r.tiles, gt)
                    grades[k] = (stt, missed, acc)
                    pred = {g: r.tiles[i].code for i, g in enumerate(gi) if g >= 0}
                    cells[k] = [pred.get(j) for j in ref_order]
                majority = [ref_codes[j] for j in ref_order]
                best = max(grades.values(), key=lambda g: g[2])[2]
                st.markdown(f"#### Answer key: {len(gt)} tiles · best pipeline names **{best:.0%}** of them correctly")
            else:
                ref = list(runs[("rfdetr_small", "dinov2")][0].tiles)
                for key, (r, _) in runs.items():
                    mm = match(r.tiles, ref)
                    ref += [t for i, t in enumerate(r.tiles) if i not in mm]
                cells = {}
                for key, (r, _) in runs.items():
                    mm = match(ref, r.tiles)
                    cells[key] = [r.tiles[mm[i]].code if i in mm else None for i in range(len(ref))]
                majority = []
                for i in range(len(ref)):
                    vals = [cells[k][i] for k in combos if cells[k][i]]
                    majority.append(max(set(vals), key=vals.count) if vals else None)
                hands = {r.hand for r, _ in runs.values()}
                st.markdown("#### All 6 pipelines read this photo the same way" if len(hands) == 1 else
                            f"#### The 6 pipelines give {len(hands)} different readings of this photo")

            for d in mp.DETECTORS:
                cols = st.columns(3, gap="medium")
                for col, c in zip(cols, mp.CLASSIFIERS):
                    r, rp = runs[(d, c)]
                    with col:
                        acc = f" · **{grades[(d, c)][2]:.0%} right**" if keyed else ""
                        st.markdown(f"**{name(d, c)}** · {len(r.tiles)} tiles{acc} · {r.timings_ms['total']:.0f} ms")
                        st.markdown(f'<div class="verdict">{verdict_short(rp)}</div>', unsafe_allow_html=True)
                        if keyed:
                            stt, missed, _ = grades[(d, c)]
                            vis = overlay(mp.draw(img, r, show_conf=False), img, color=WRONG,
                                          solid=[r.tiles[i].box for i, s in enumerate(stt) if s != "correct"],
                                          dashed=[gt[j][0] for j in missed])
                        else:
                            odd = [r.tiles[j].box for i, j in match(ref, r.tiles).items()
                                   if r.tiles[j].code != majority[i]]
                            vis = overlay(mp.draw(img, r, show_conf=False), img, solid=odd)
                        st.image(vis, width="stretch")
            st.markdown(legend(SWATCH.format(WRONG, "wrong label or false alarm") + MISSED_LEGEND.format("missed tile")
                               if keyed else SWATCH.format(HILITE, "differs from the majority reading")),
                        unsafe_allow_html=True)

            n_cols = len(majority)
            agree_lbl = "matches the answer key" if keyed else "agrees with majority"
            st.markdown("##### Tile-by-tile " + ("check against the answer key" if keyed else "agreement"))
            hm = pd.DataFrame([{"pipeline": name(*k), "tile #": i + 1, "label": cells[k][i] or "–",
                                "answer": majority[i] or "–",
                                "status": ("missed" if cells[k][i] is None else
                                           agree_lbl if cells[k][i] == majority[i] else "differs")}
                               for k in combos for i in range(n_cols)])
            if keyed:   # an extra top row with the correct answers
                hm = pd.concat([pd.DataFrame([{"pipeline": "✔ Answer key", "tile #": i + 1, "label": majority[i],
                                               "answer": majority[i], "status": "answer"} for i in range(n_cols)]), hm])
            y_order = (["✔ Answer key"] if keyed else []) + order
            base = alt.Chart(hm).encode(x=alt.X("tile #:O", axis=alt.Axis(labelAngle=0)),
                                        y=alt.Y("pipeline:N", sort=y_order, title=None,
                                                axis=alt.Axis(labelLimit=320, labelFontSize=12)))
            rect = base.mark_rect(stroke="white", strokeWidth=1.5).encode(
                color=alt.Color("status:N", scale=alt.Scale(
                    domain=["answer", agree_lbl, "differs", "missed"],
                    range=["#e6eefc", "#cfe8d5", "#f2a600" if not keyed else "#f08a8a", "#d9d9d9"]),
                    legend=alt.Legend(orient="top", title=None)),
                tooltip=["pipeline", "tile #", "label", "answer", "status"])
            txt = base.mark_text(fontSize=13 if n_cols <= 30 else 9).encode(text="label:N")
            st.altair_chart((rect + txt).properties(height=300 if not keyed else 330), width="stretch")

            st.markdown("##### " + ("Accuracy, speed and verdict" if keyed else "Speed and verdict"))
            sp = pd.DataFrame([{"pipeline": name(*k), "detector": mp.DETECTORS[k[0]],
                                "ms per photo": r.timings_ms["total"], "verdict": rp.headline,
                                "accuracy": grades[k][2] if keyed else np.nan, "tiles": len(r.tiles)}
                               for k, (r, rp) in runs.items()])
            charts = []
            if keyed:
                charts.append((alt.Chart(sp).mark_bar(cornerRadiusEnd=4)
                               .encode(x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0, 1]),
                                               axis=alt.Axis(format="%"), title="tiles named correctly"),
                                       y=alt.Y("pipeline:N", sort=order, title=None,
                                               axis=alt.Axis(labelLimit=320, labelFontSize=12)),
                                       color=alt.Color("detector:N", scale=alt.Scale(range=["#e8833a", "#3a7be8"]),
                                                       legend=None),
                                       tooltip=["pipeline", alt.Tooltip("accuracy:Q", format=".0%")]))
                              + alt.Chart(sp).mark_text(align="left", dx=6, fontSize=13)
                              .encode(x="accuracy:Q", y=alt.Y("pipeline:N", sort=order),
                                      text=alt.Text("accuracy:Q", format=".0%")))
            charts.append((alt.Chart(sp).mark_bar(cornerRadiusEnd=4)
                           .encode(x=alt.X("ms per photo:Q"),
                                   y=alt.Y("pipeline:N", sort=order, title=None,
                                           axis=alt.Axis(labelLimit=320, labelFontSize=12, labels=not keyed)),
                                   color=alt.Color("detector:N", scale=alt.Scale(range=["#e8833a", "#3a7be8"]),
                                                   legend=None),
                                   tooltip=["pipeline", "tiles", "verdict", alt.Tooltip("ms per photo:Q", format=".0f")]))
                          + alt.Chart(sp).mark_text(align="left", dx=6, fontSize=13)
                          .encode(x="ms per photo:Q", y=alt.Y("pipeline:N", sort=order), text="verdict:N"))
            if keyed:
                cc = st.columns([1, 1.3])
                cc[0].altair_chart(charts[0].properties(height=260), width="stretch")
                cc[1].altair_chart(charts[1].properties(height=260), width="stretch")
            else:
                st.altair_chart(charts[0].properties(height=260), width="stretch")
