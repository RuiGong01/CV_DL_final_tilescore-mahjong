"""TileScore: snap a photo of mahjong tiles, get the hand and its score.

Streamlit front end for the end-to-end system (Task 1 detectors + Task 2 classifiers + Task 3 integration).
Run (inside tilescore/):  uv run streamlit run app.py
"""
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import core.pipeline as mp
from core.hand_analysis import WINDS, analyse
from core.pipeline import mc

HERE = Path(__file__).resolve().parent
SAMPLES, RESULTS, FIGS, DOCS = HERE / "samples", HERE / "results", HERE / "figures", HERE / "docs"
MAX_SIDE = 4608  # larger uploads are downscaled before inference (dataset photos are at most 4608 px)

# Unicode mahjong glyphs in the shared Tenhou order (1m..9m, 1p..9p, 1s..9s, E S W N White Green Red)
GLYPH = ([chr(0x1F007 + i) for i in range(9)] + [chr(0x1F019 + i) for i in range(9)]
         + [chr(0x1F010 + i) for i in range(9)]
         + [chr(c) for c in (0x1F000, 0x1F001, 0x1F002, 0x1F003, 0x1F006, 0x1F005, 0x1F004)])
HEX = {k: "#%02x%02x%02x" % v for k, v in mp.SUIT_COLORS.items()}
STATUS_STYLE = {  # status -> (accent colour, icon)
    "win": ("#0aac23", "🏆"), "ready": ("#257de0", "⏳"), "not_ready": ("#8a8a8a", "🧩"),
    "win_no_yaku": ("#f2a600", "⚠️"), "wrong_size": ("#8a8a8a", "📷"), "invalid": ("#dc3c3d", "⛔"),
}

st.set_page_config(page_title="TileScore · mahjong scoring", page_icon="🀄", layout="wide",
                   initial_sidebar_state="auto")   # auto = collapsed on phones

st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px;}
h1 {font-size: clamp(1.6rem, 3.4vw, 2.4rem) !important; margin-bottom: 0 !important;}
.tagline {font-size: clamp(.95rem, 1.8vw, 1.1rem); opacity: .8; margin: .1rem 0 .8rem;}
.scorecard {border-left: 6px solid var(--a); border-radius: .6rem; padding: .8rem 1rem .85rem;
            background: color-mix(in srgb, var(--a) 10%, transparent); margin-bottom: .9rem;}
.scorecard .h {font-size: clamp(1.15rem, 2.4vw, 1.5rem); font-weight: 700; line-height: 1.25;}
.scorecard .d {font-size: .92rem; opacity: .9; margin-top: .3rem;}
.chip {display: inline-block; padding: .1rem .55rem; margin: .35rem .3rem 0 0; border-radius: 1rem;
       font-size: .8rem; background: color-mix(in srgb, var(--a) 18%, transparent);}
.hand {font-family: ui-monospace, Menlo, Consolas, monospace; font-size: clamp(1rem, 2.3vw, 1.3rem);
       padding: .45rem .75rem; border-radius: .5rem; background: rgba(127,127,127,.12); word-break: break-all;}
.suit {margin: .55rem 0 .25rem; font-weight: 600; font-size: .92rem;}
.tiles {display: flex; flex-wrap: wrap; gap: .35rem;}
.tile {display: flex; flex-direction: column; align-items: center; min-width: 3rem; padding: .2rem .3rem .3rem;
       border-radius: .45rem; border: 2px solid var(--c); background: rgba(127,127,127,.06);}
.tile .g {font-size: 2.05rem; line-height: 1.15;}
.tile .c {font-family: ui-monospace, monospace; font-size: .8rem; font-weight: 600; color: var(--c);}
.tile .n {font-size: .66rem; opacity: .75;}
.tile.low {border-style: dashed; opacity: .8;}
.inv {display: grid; grid-template-columns: repeat(9, minmax(2.6rem, 1fr)); gap: .3rem; margin-bottom: .5rem;}
.inv div {text-align: center; border-radius: .35rem; padding: .15rem 0; font-size: .78rem;
          background: rgba(127,127,127,.08); border: 1px solid rgba(127,127,127,.25);}
.inv .g {font-size: 1.45rem; display: block; line-height: 1.2;}
.inv .over {border: 2px solid #dc3c3d;} .inv .zero {opacity: .45;}
.legend span {display: inline-block; margin-right: .9rem; font-size: .85rem;}
.legend i {display: inline-block; width: .8rem; height: .8rem; border-radius: .2rem; margin-right: .3rem;
           vertical-align: -1px;}
@media (max-width: 640px) {
  .block-container {padding-left: .8rem; padding-right: .8rem;}
  .tile {min-width: 2.5rem;} .tile .g {font-size: 1.65rem;}
  .inv {grid-template-columns: repeat(5, 1fr);}
  [data-testid="stMetricValue"] {font-size: 1.25rem;}
}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- model + inference helpers
@st.cache_resource(show_spinner="Loading models (first run only)…")
def get_pipeline():
    return mp.Pipeline()


@st.cache_resource(show_spinner=False)
def warm(detector, classifier):
    pipe = get_pipeline()
    pipe.detector(detector)
    pipe.classifier(classifier)
    pipe.run(Image.new("RGB", (640, 480), (200, 200, 200)), detector, classifier)  # CUDA warm-up
    return True


def prepare(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.BICUBIC)
    return img


@st.cache_data(show_spinner=False, max_entries=32)
def run_cached(img_bytes: bytes, detector, classifier, conf, dedup):
    img = prepare(Image.open(io.BytesIO(img_bytes)))
    res = get_pipeline().run(img, detector, classifier, conf, dedup)
    return img, res


# ---------------------------------------------------------------- rendering helpers
SAMPLE_ORDER = ("ext_win_", "ext_", "sample_")


def sample_key(p: Path):
    return next(i for i, pre in enumerate(SAMPLE_ORDER) if p.name.startswith(pre)), p.name


def sample_label(name: str) -> str:
    n = int(re.search(r"(\d+)tiles", name)[1])
    if name.startswith("ext_win_"):
        extra = " + flower tiles" if name.split('_')[3] == "014" else ""
        return f"🏆 Winning hand {name.split('_')[3]} (unseen tile set) · {n} tiles{extra}"
    if name.startswith("ext_"):
        kind = {"riichi": "Japanese riichi tiles", "chinese": "Chinese tiles, other set"}[name.split("_")[1]]
        return f"Unseen: {kind}{' (hard case)' if '_hard_' in name else ''} · {n} tiles"
    return f"Training-style photo #{int(name.split('_')[1])} · {n} tile{'s' if n > 1 else ''}"


def scorecard_html(rep) -> str:
    color, icon = STATUS_STYLE[rep.status]
    chips = "".join(f'<span class="chip">{y}</span>' for y in rep.yaku)
    chips += "".join(f'<span class="chip">wait {w} {GLYPH[mc.CODE_TO_IDX[w]]}</span>' for w in rep.waits)
    return (f'<div class="scorecard" style="--a:{color}"><div class="h">{icon} {rep.headline}</div>'
            f'<div class="d">{rep.detail}</div>{chips}</div>')


def tiles_html(res: mp.Result, low_thr: float) -> str:
    parts = []
    for suit in "mpsz":
        ts = sorted([t for t in res.tiles if t.code[1] == suit], key=lambda t: t.label)
        if not ts:
            continue
        chips = "".join(
            f'<div class="tile{" low" if t.prob < low_thr else ""}" style="--c:{HEX[suit]}" '
            f'title="{t.name} · {t.prob:.0%}"><span class="g">{GLYPH[t.label]}</span>'
            f'<span class="c">{t.code}</span><span class="n">{t.prob:.0%}</span></div>' for t in ts)
        parts.append(f'<div class="suit" style="color:{HEX[suit]}">{mp.SUIT_NAMES[suit]} · {len(ts)}</div>'
                     f'<div class="tiles">{chips}</div>')
    return "".join(parts)


def inventory_html(counts) -> str:
    rows = []
    for start, end in ((0, 9), (9, 18), (18, 27), (27, 34)):
        cells = "".join(
            f'<div class="{"over" if counts[i] > 4 else "zero" if counts[i] == 0 else ""}">'
            f'<span class="g">{GLYPH[i]}</span>{counts[i]}/4</div>' for i in range(start, end))
        rows.append(f'<div class="inv">{cells}</div>')
    return "".join(rows)


def legend():
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{HEX[s]}"></i>{mp.SUIT_NAMES[s]}</span>' for s in "mpsz") + "</div>"


def tiles_df(res: mp.Result, classifier) -> pd.DataFrame:
    rows = [{"#": i, "tile": t.code, "name": t.name, "confidence": t.prob,
             "detector says": mc.TENHOU_CODES[t.det_label], "detector score": t.det_score, "agree": t.agree,
             "x0": round(t.box[0]), "y0": round(t.box[1]), "x1": round(t.box[2]), "y1": round(t.box[3])}
            for i, t in enumerate(res.tiles, 1)]
    df = pd.DataFrame(rows)
    if classifier == "none" and not df.empty:
        df = df.drop(columns=["detector says", "agree"])
    return df


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    st.subheader("Models", divider="gray")
    detector = st.selectbox("Tile detector", list(mp.DETECTORS), index=1, format_func=mp.DETECTORS.get,
                            help="Finds the tiles (Task 1). RF-DETR is more accurate and finds more tiles on unseen "
                                 "tile sets; YOLO26n is faster and much smaller (edge devices).")
    classifier = st.selectbox("Tile classifier", list(mp.CLASSIFIERS), index=2, format_func=mp.CLASSIFIERS.get,
                              help="Names each tile (Task 2). 'Detector's own label' skips this stage. DINOv2 is the "
                                   "most robust on unseen tile sets.")
    st.subheader("Scoring rules", divider="gray")
    c1, c2 = st.columns(2)
    seat = c1.selectbox("Seat wind", list(WINDS), index=0)
    rnd = c2.selectbox("Round wind", list(WINDS), index=0)
    tsumo = st.radio("Won by", ["Self-draw (tsumo)", "Discard (ron)"], horizontal=True) == "Self-draw (tsumo)"
    riichi = st.checkbox("Riichi declared")
    st.caption("Japanese riichi scoring (open-source `mahjong` library). Closed hand assumed; the best-scoring "
               "winning tile is used.")
    with st.expander("Advanced"):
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

st.title("🀄 TileScore")
st.markdown('<div class="tagline">Snap the tiles, get the score: an automatic mahjong scoring assistant for '
            'players, clubs and smart tables.</div>', unsafe_allow_html=True)

tab_score, tab_compare, tab_eval, tab_biz, tab_about = st.tabs(
    ["🀄 Score a hand", "⚖️ Compare models", "📊 Results", "💼 Business case", "ℹ️ How it works"])

samples = sorted(SAMPLES.glob("*.jpg"), key=sample_key)

# ---------------------------------------------------------------- score a hand
with tab_score:
    src = st.radio("Image source", ["Sample photo", "Upload", "Camera"], horizontal=True, label_visibility="collapsed")
    img_bytes, label = None, None
    if src == "Sample photo":
        if samples:
            pick = st.selectbox("Sample photo", options=[p.name for p in samples], format_func=sample_label,
                                help="'Unseen' photos come from public datasets never used in training "
                                     "(credits in samples/CREDITS.md).")
            img_bytes, label = (SAMPLES / pick).read_bytes(), pick
        else:
            st.info("No sample photos found in samples/. Upload one instead.")
    elif src == "Upload":
        up = st.file_uploader("Upload a photo of one player's hand (or any tiles)", type=["jpg", "jpeg", "png", "webp"])
        if up:
            img_bytes, label = up.getvalue(), up.name
    else:
        cam = st.camera_input("Photograph the hand: face-up, roughly top-down, good light")
        if cam:
            img_bytes, label = cam.getvalue(), "camera.jpg"
    st.session_state["img_bytes"] = img_bytes

    if img_bytes:
        warm(detector, classifier)
        with st.spinner("Reading tiles…"):
            img, res = run_cached(img_bytes, detector, classifier, conf, dedup)
        rep = analyse(res.codes, seat, rnd, tsumo, riichi)
        n = len(res.tiles)
        low = sum(t.prob < low_thr for t in res.tiles)
        set_aside = []
        # Human-in-the-loop fallback: extra tiles in the photo (e.g. flower tiles, which are not among the 34
        # trained classes) come out low-confidence. If leaving the flagged tiles out gives a scoreable 13/14-tile
        # hand, score that and say so, instead of refusing to score.
        if rep.status in ("wrong_size", "invalid") and low:
            sure = [t.code for t in res.tiles if t.prob >= low_thr]
            alt = analyse(sure, seat, rnd, tsumo, riichi)
            if alt.status not in ("wrong_size", "invalid"):
                set_aside = [t for t in res.tiles if t.prob < low_thr]
                rep = alt
                rep.detail += (f" Scored without the {len(set_aside)} flagged tile(s) "
                               f"({', '.join(t.code for t in set_aside)} at {', '.join(f'{t.prob:.0%}' for t in set_aside)}): "
                               "they are uncertain reads, e.g. flower/season tiles the model was never trained on. "
                               "Check them before accepting the score.")
        dis = sum(not t.agree for t in res.tiles) if classifier != "none" else 0

        m = st.columns(4)
        if set_aside:
            m[0].metric("Tiles scored / read", f"{n - len(set_aside)} / {n}",
                        help="Flagged tiles were set aside so the rest forms a scoreable hand.")
        else:
            m[0].metric("Tiles read", n)
        m[1].metric("Score", f"{rep.points:,}" if rep.points else "–",
                    help="Riichi points for a winning 14-tile hand under the sidebar rules.")
        m[2].metric("Need a human check", low, help=f"Tiles below {low_thr:.0%} classifier confidence.")
        m[3].metric("Latency", f"{res.timings_ms['total']:.0f} ms",
                    help=f"detect {res.timings_ms['detect']:.0f} ms + classify {res.timings_ms['classify']:.0f} ms")

        left, right = st.columns([3, 2], gap="large")
        with left:
            vis = mp.draw(img, res, show_conf=show_conf)
            st.image(vis, width="stretch")
            st.markdown(legend(), unsafe_allow_html=True)
            if dis:
                st.caption(f"Thin outline = {dis} tile(s) where the classifier overruled the detector's own label.")
        with right:
            if n == 0:
                st.warning("No tiles detected. Try lowering the detection confidence, or a closer, better-lit photo.")
            else:
                st.markdown(scorecard_html(rep), unsafe_allow_html=True)
                st.markdown("**Hand**")
                st.markdown(f'<div class="hand">{res.hand}</div>', unsafe_allow_html=True)
                st.markdown(tiles_html(res, low_thr), unsafe_allow_html=True)
                if low:
                    st.caption(f"Dashed tiles are below {low_thr:.0%} confidence: confirm them before trusting the score.")

        df = tiles_df(res, classifier)
        with st.expander(f"Per-tile details ({n})"):
            st.dataframe(df, hide_index=True, width="stretch",
                         column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
                                        "detector score": st.column_config.NumberColumn(format="%.2f")})
        with st.expander("Tile inventory / full-set check (automatic table use case)"):
            st.caption("Copies of each tile in the photo. A complete set has 4 of every tile (136 in total); "
                       "red = more than 4, which means a misread.")
            st.markdown(inventory_html(rep.counts), unsafe_allow_html=True)
            missing = sum(rep.missing_for_full_set.values())
            st.caption(f"{int(rep.counts.sum())}/136 tiles present · {missing} missing for a complete set.")
        d1, d2, d3 = st.columns(3)
        buf = io.BytesIO(); vis.save(buf, format="PNG")
        stem = Path(label or "image").stem
        d1.download_button("⬇️ Annotated image", buf.getvalue(), f"{stem}_tiles.png", "image/png", width="stretch")
        d2.download_button("⬇️ Tiles CSV", df.to_csv(index=False), f"{stem}_tiles.csv", "text/csv", width="stretch")
        d3.download_button("⬇️ Result JSON", json.dumps({
            "image": label, "detector": detector, "classifier": classifier, "conf": conf, "hand": res.hand,
            "score": {"status": rep.status, "set_aside_tiles": [t.code for t in set_aside], "headline": rep.headline, "points": rep.points, "han": rep.han,
                      "fu": rep.fu, "yaku": rep.yaku, "waits": rep.waits,
                      "rules": {"seat": seat, "round": rnd, "tsumo": tsumo, "riichi": riichi}},
            "tiles": df.to_dict("records"), "timings_ms": res.timings_ms}, indent=2, default=float),
            f"{stem}_tiles.json", "application/json", width="stretch")

# ---------------------------------------------------------------- compare
with tab_compare:
    st.markdown("Run **all six configurations** (2 detectors × {own label, ResNet-50, DINOv2}) on the current photo "
                "and see how the hand and score change.")
    b = st.session_state.get("img_bytes")
    if not b:
        st.info("Pick or upload a photo in the **Score a hand** tab first.")
    elif st.button("Run comparison", type="primary"):
        rows, prog = [], st.progress(0.0)
        combos = [(d, c) for d in mp.DETECTORS for c in mp.CLASSIFIERS]
        for i, (d, c) in enumerate(combos):
            warm(d, c)
            _, r = run_cached(b, d, c, conf, dedup)
            rp = analyse(r.codes, seat, rnd, tsumo, riichi)
            rows.append({"detector": mp.DETECTORS[d], "labels from": mp.CLASSIFIERS[c], "tiles": len(r.tiles),
                         "hand": r.hand, "verdict": rp.headline,
                         "mean conf.": np.mean([t.prob for t in r.tiles]) if r.tiles else np.nan,
                         "latency (ms)": round(r.timings_ms["total"])})
            prog.progress((i + 1) / len(combos))
        prog.empty()
        cmp = pd.DataFrame(rows)
        st.dataframe(cmp, hide_index=True, width="stretch",
                     column_config={"mean conf.": st.column_config.NumberColumn(format="%.2f")})
        hands = cmp["hand"].nunique()
        st.caption("All six configurations agree on the hand." if hands == 1 else
                   f"{hands} different readings. One misread tile can turn a winning hand into a non-winning one, "
                   "which is why the per-tile classifier matters for scoring.")

# ---------------------------------------------------------------- evaluation
with tab_eval:
    p = RESULTS / "end_to_end_summary.csv"
    if not p.exists():
        st.info("Run `uv run python scripts/evaluate_end_to_end.py` to produce the test-set results.")
    else:
        s = pd.read_csv(p)
        s = s[s.agnostic_nms].sort_values("end_to_end_tile_accuracy", ascending=False)
        best = s.iloc[0]
        st.markdown(f"**Training-style test set.** 214 photos · 1,695 tiles · Task 1 matching protocol (score ≥ 0.25, "
                    f"IoU ≥ 0.5). Best: **{best.config}**, tile accuracy **{best.end_to_end_tile_accuracy:.1%}**.")
        view = s[["config", "end_to_end_tile_accuracy", "end_to_end_macro_F1", "conditional_accuracy",
                  "image_exact_rate", "missed", "false_alarms", "total_ms"]].rename(columns={
                      "end_to_end_tile_accuracy": "tile acc.", "end_to_end_macro_F1": "macro-F1",
                      "conditional_accuracy": "acc. on found tiles", "image_exact_rate": "photos 100% right",
                      "total_ms": "ms / photo"})
        pct = {c: st.column_config.NumberColumn(format="percent") for c in ["tile acc.", "macro-F1", "acc. on found tiles", "photos 100% right"]}
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={**pct, "ms / photo": st.column_config.NumberColumn(format="%.0f")})
        g = RESULTS / "classifier_gain_bootstrap.csv"
        if g.exists():
            st.markdown("**Does stage 2 help?** Accuracy gain over the detector's own label (95% paired bootstrap CI over photos):")
            gd = pd.read_csv(g)
            gd["detector"] = gd.detector.map(mp.DETECTORS); gd["classifier"] = gd.classifier.map(mp.CLASSIFIERS)
            st.dataframe(gd.round(2), hide_index=True, width="stretch")
        ext = RESULTS / "external"
        if (ext / "detection_summary.csv").exists():
            st.markdown("**Unseen tile sets** (public datasets never used in training). Our test split shares photo "
                        "sessions with the training data, so these show how a new customer's tiles would fare:")
            d = pd.read_csv(ext / "detection_summary.csv")
            d = d[["dataset", "n_images", "n_tiles", "config", "tile_recall_loc", "conditional_accuracy",
                   "end_to_end_tile_accuracy"]].rename(columns={
                       "n_images": "photos", "n_tiles": "tiles", "tile_recall_loc": "tiles found",
                       "conditional_accuracy": "acc. on found tiles", "end_to_end_tile_accuracy": "tile acc."})
            d["dataset"] = d.dataset.map({"rf_riichi": "Japanese riichi", "rf_chinese": "Chinese (other set)"})
            st.dataframe(d, hide_index=True, width="stretch", column_config={
                c: st.column_config.NumberColumn(format="percent") for c in ["tiles found", "acc. on found tiles", "tile acc."]})
            sgl = pd.read_csv(ext / "single_tile_summary.csv")
            sgl = sgl.pivot_table(index="dataset", columns="model", values="top1").rename(
                index={"camerash": "Web photos, many brands", "mahjong_soul": "Digital game tiles"},
                columns={"resnet50": "ResNet-50", "dinov2": "DINOv2", "yolo26n": "YOLO26n own label",
                         "rfdetr_small": "RF-DETR own label"})
            st.caption("Single-tile images, top-1 accuracy (a detector that finds no tile counts as wrong):")
            st.dataframe(sgl, width="stretch", column_config={c: st.column_config.NumberColumn(format="percent") for c in sgl.columns})
            st.caption("Onboarding a new tile set (5 labelled crops per tile) is described in docs/ONBOARDING_NEW_TILE_SET.md.")
        figs = sorted(FIGS.glob("*.png"))
        cols = st.columns(2)
        for i, f in enumerate(figs):
            cols[i % 2].image(str(f), caption=f.stem.replace("_", " "), width="stretch")

# ---------------------------------------------------------------- business case
with tab_biz:
    def doc(name):  # render a docs/*.md file; in-app, links to sibling docs become plain file names
        f = DOCS / name
        return re.sub(r"\[([^\]]+)\]\([^)]+\.md\)", r"`docs/\1`", f.read_text()) if f.exists() else f"See docs/{name}."
    st.markdown(doc("BUSINESS_CASE.md"))
    with st.expander("🧩 How a new club's tile set is onboarded (docs/ONBOARDING_NEW_TILE_SET.md)"):
        st.markdown(doc("ONBOARDING_NEW_TILE_SET.md"))

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("""
**Pipeline**

1. **Detect** (Task 1). YOLO26n or RF-DETR-Small finds every tile and gives a box, a score and its own 34-class guess.
2. **De-duplicate.** Class-agnostic NMS (IoU 0.7) keeps one box per physical tile.
3. **Crop** (shared `mahjong_common.crop_tile`). Each box is expanded by 10% on each side and cut from the *full-resolution* photo.
4. **Classify** (Task 2). ResNet-50 or fine-tuned DINOv2 ViT-S/14 relabels each crop (224 px letterbox, ImageNet normalization).
5. **Hand.** Tiles are sorted into reading order and written in Tenhou notation (`123m456p789s11z`).
6. **Score** (`core/hand_analysis.py`). Physical check (at most 4 of each tile), then riichi scoring of a 14-tile winning
   hand, the waiting tiles of a 13-tile ready hand, or the number of tiles still needed (shanten).

The detector sees the photo downscaled to 640 px, where a tile is only ~30–60 px tall. The classifier sees each tile
at full resolution, which is why a second stage can fix fine-grained mistakes such as 2s vs 3s or 6p vs 8p. One
misread tile changes the score, so per-tile accuracy is what a scoring product lives on.

Docs: `docs/MODEL_OPERATIONS.md` (deployment and maintenance), `docs/ONBOARDING_NEW_TILE_SET.md` (adding a new
customer's tile set), `docs/BUSINESS_CASE.md`, `docs/RESULTS.md`.
""")
