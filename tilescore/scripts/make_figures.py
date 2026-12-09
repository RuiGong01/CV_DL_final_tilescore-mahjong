"""Figures for the Task 3 section of the report / slides (reads results/ from evaluate_end_to_end.py).

Usage:  uv run python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))   # tilescore/ on the path -> `core` package
import core.pipeline as mp

HERE = Path(__file__).resolve().parent.parent   # tilescore/
RES, FIG = HERE / "results", HERE / "figures"
# Reference categorical palette, fixed order: label source -> slot (own label, ResNet-50, DINOv2)
COLOR = {"none": "#257de0", "resnet50": "#f47230", "dinov2": "#00b894"}
LABEL = {"none": "Detector's own label", "resnet50": "+ ResNet-50", "dinov2": "+ DINOv2"}
MARK = {"none": "o", "resnet50": "s", "dinov2": "D"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def fig_accuracy(s):
    """Dot plot (not bars: the differences are ~1 point, so a zero-based bar would hide them)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, metric, title in zip(axes, ["end_to_end_tile_accuracy", "end_to_end_macro_F1"],
                                 ["End-to-end tile accuracy", "End-to-end macro-F1 (34 classes)"]):
        for yi, d in enumerate(mp.DETECTORS):
            for c in COLOR:
                v = s[(s.detector == d) & (s.classifier == c)][metric].iloc[0] * 100
                ax.scatter(v, yi, s=90, color=COLOR[c], marker=MARK[c], edgecolor="white", linewidth=2, zorder=3,
                           label=LABEL[c] if yi == 0 else None)
                dy = -16 if c == "resnet50" else 9   # alternate above/below so close values never collide
                ax.annotate(f"{v:.1f}", (v, yi), xytext=(0, dy), textcoords="offset points", ha="center",
                            fontsize=9, color=INK)
        ax.set_yticks(range(len(mp.DETECTORS)), list(mp.DETECTORS.values()))
        ax.set_ylim(-0.6, len(mp.DETECTORS) - 0.4)
        ax.set_title(title, loc="left")
        ax.set_xlabel("% on 214 test photos (1,695 tiles)")
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim(); ax.set_xlim(lo - 0.4, hi + 0.4)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.28), ncol=3)
    fig.savefig(FIG / "e2e_accuracy_by_config.png"); plt.close(fig)


def fig_gain(g):
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    rows = [(d, c) for d in mp.DETECTORS for c in ("resnet50", "dinov2")]
    for i, (d, c) in enumerate(rows):
        r = g[(g.detector == d) & (g.classifier == c)].iloc[0]
        ax.errorbar(r.gain_pts, i, xerr=[[r.gain_pts - r.ci95_low], [r.ci95_high - r.gain_pts]], fmt=MARK[c],
                    color=COLOR[c], ms=9, mec="white", mew=2, elinewidth=2, capsize=0, zorder=3)
        ax.annotate(f"{r.gain_pts:+.2f} pts  [{r.ci95_low:+.2f}, {r.ci95_high:+.2f}]", (r.ci95_high, i),
                    xytext=(8, -4), textcoords="offset points", fontsize=9, color=INK)
    ax.axvline(0, color=AXIS, lw=1.5, zorder=1)
    ax.set_yticks(range(len(rows)), [f"{mp.DETECTORS[d]} {LABEL[c]}" for d, c in rows])
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    lo, hi = ax.get_xlim(); ax.set_xlim(min(lo, -0.5), hi + (hi - lo) * 0.9)
    ax.set_xlabel("Tile-accuracy gain over the detector's own label (points, 95% paired bootstrap CI)")
    ax.set_title("Does the stage-2 classifier help?", loc="left")
    fig.savefig(FIG / "classifier_gain.png"); plt.close(fig)


def fig_latency(s):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for _, r in s.iterrows():
        left = (r.detector, r.classifier) == ("yolo26n", "dinov2")   # its right side is taken by RF-DETR + ResNet-50
        ax.scatter(r.total_ms, r.end_to_end_tile_accuracy * 100, s=110, color=COLOR[r.classifier],
                   marker=MARK[r.classifier], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{mp.DETECTORS[r.detector]} {LABEL[r.classifier]}", (r.total_ms, r.end_to_end_tile_accuracy * 100),
                    xytext=(-9, 0) if left else (9, 0), ha="right" if left else "left",
                    textcoords="offset points", fontsize=8.5, color=INK, va="center")
    ax.set_xlabel("Mean latency per photo, ms (RTX 4070 Laptop; detect + crop + classify)")
    ax.set_ylabel("End-to-end tile accuracy, %")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo - (hi - lo) * 0.25, hi + (hi - lo) * 0.35)
    ax.set_title("Accuracy vs. latency", loc="left")
    for c in COLOR:
        ax.scatter([], [], color=COLOR[c], marker=MARK[c], s=70, label=LABEL[c])
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(FIG / "latency_vs_accuracy.png"); plt.close(fig)


def fig_confusions(tp, det, best_cls, k=10):
    """Most frequent label errors on matched tiles: detector-only vs best classifier, same boxes."""
    t = tp[(tp.detector == det) & (tp["gt"] != "background")]
    pairs = {}
    for c in ("none", best_cls):
        w = t[t[f"pred_{c}"] != t["gt"]]
        pairs[c] = (w["gt"] + " → " + w[f"pred_{c}"]).value_counts()
    top = pairs["none"].add(pairs[best_cls], fill_value=0).sort_values(ascending=False).index[:k]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * k + 1.2))
    y = np.arange(len(top)); h = 0.38
    for off, c in ((-h / 2, "none"), (h / 2, best_cls)):
        v = [pairs[c].get(p, 0) for p in top]
        ax.barh(y + off, v, height=h - 0.04, color=COLOR[c], label=LABEL[c])
        for yi, vi in zip(y + off, v):
            if vi: ax.annotate(str(int(vi)), (vi, yi), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, top); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of tiles (true → predicted)")
    ax.set_title(f"Most common label errors, {mp.DETECTORS[det]} boxes", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "top_confusions.png"); plt.close(fig)


def fig_example(tp, det, best_cls):
    """Photo where the classifier fixed the most detector labels: side by side."""
    t = tp[(tp.detector == det) & (tp["gt"] != "background")]
    fixed = t[(t.pred_none != t["gt"]) & (t[f"pred_{best_cls}"] == t["gt"])].groupby("image").size()
    if fixed.empty:
        return
    name = fixed.idxmax()
    img = mp.mc.load_image(mp.ROOT / "data" / "mahjong-vtacs-mexax-m4vyu-sjtd-2" / "test" / name)
    pipe = mp.Pipeline()
    panels = []
    for c in ("none", best_cls):
        r = pipe.run(img, det, c)
        panels.append((mp.draw(img, r, max_side=1400), f"{mp.DETECTORS[det]} {LABEL[c]}\n{r.hand}"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), layout="constrained")
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im); ax.set_title(title, fontsize=10, loc="left"); ax.axis("off")
    fig.suptitle(f"Stage-2 classifier corrects {fixed.max()} tile(s) on this test photo", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.savefig(FIG / "example_correction.png"); plt.close(fig)


def fig_generalization(s):
    """Accuracy on the in-distribution test split vs. the external sets (RF-DETR boxes for photo sets)."""
    ext = RES / "external"
    det = pd.read_csv(ext / "detection_summary.csv")
    single = pd.read_csv(ext / "single_tile_summary.csv")
    rows = []   # (label, {classifier: accuracy})
    m = s[s.detector == "rfdetr_small"].set_index("classifier").end_to_end_tile_accuracy
    rows.append(("MJOD test split (in-distribution)\nfull pipeline, 1,695 tiles", m.to_dict()))
    for name, lab in [("rf_chinese", "Chinese tiles, 640-px photos\nfull pipeline, 8,979 tiles"),
                      ("rf_riichi", "Japanese riichi tiles\nfull pipeline, 771 tiles")]:
        d = det[(det.dataset == name) & (det.detector == "rfdetr_small")].set_index("classifier")
        rows.append((lab, d.end_to_end_tile_accuracy.to_dict()))
    for name, lab in [("camerash", "Web photos, many brands\nsingle tiles, 541"),
                      ("mahjong_soul", "Digital game tiles\nsingle tiles, 217")]:
        d = single[single.dataset == name].set_index("model").top1
        rows.append((lab, {"none": d["rfdetr_small"], "resnet50": d["resnet50"], "dinov2": d["dinov2"]}))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for yi, (lab, vals) in enumerate(rows):
        xs = [vals[c] * 100 for c in COLOR]
        ax.plot([min(xs), max(xs)], [yi, yi], color=GRID, lw=2, zorder=1)
        for c in COLOR:
            v = vals[c] * 100
            ax.scatter(v, yi, s=95, color=COLOR[c], marker=MARK[c], edgecolor="white", linewidth=2, zorder=3,
                       label=LABEL[c] if yi == 0 else None)
            if yi == 0 and c == "none":   # in-distribution values are within 2 pts: put this one to the left
                ax.annotate(f"{v:.0f}", (v, yi), xytext=(-10, 0), textcoords="offset points", ha="right",
                            va="center", fontsize=8.5, color=INK)
                continue
            ax.annotate(f"{v:.0f}", (v, yi), xytext=(0, -16 if c == "resnet50" else 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK)
    ax.axhline(0.5, color=AXIS, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 104); ax.set_xlabel("Tile accuracy, % (photo sets: RF-DETR boxes; own label = RF-DETR's class head)")
    ax.set_title("Out-of-distribution: the stage-2 classifier, especially DINOv2, holds up", loc="left")
    ax.legend(loc="lower left", fontsize=9, ncol=3, bbox_to_anchor=(0, -0.32))
    fig.savefig(FIG / "generalization_external.png"); plt.close(fig)


def fig_external_example():
    """Riichi photo: RF-DETR own labels vs + DINOv2 (photo with the largest number of fixed tiles)."""
    t = pd.read_csv(RES / "external" / "tile_predictions.csv")
    t = t[(t.dataset == "rf_riichi") & (t.detector == "rfdetr_small") & (t["gt"] != "background")]
    fixed = t[(t.pred_none != t["gt"]) & (t.pred_dinov2 == t["gt"])].groupby("image").size()
    name = fixed.idxmax()
    path = next(p for s in ("valid", "test") for p in [mp.ROOT / "data/external/rf_riichi" / s / name] if p.exists())
    img = mp.mc.load_image(path)
    pipe = mp.Pipeline()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), layout="constrained")
    for ax, c in zip(axes, ("none", "dinov2")):
        r = pipe.run(img, "rfdetr_small", c)
        g = t[t.image == name]
        acc = (g[f"pred_{c}"] == g["gt"]).mean()
        ax.imshow(mp.draw(img, r, max_side=1200)); ax.axis("off")
        ax.set_title(f"RF-DETR Small {LABEL[c]}: {acc:.0%} of matched tiles correct", fontsize=10, loc="left")
    fig.suptitle("Japanese riichi tiles (never seen in training)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.savefig(FIG / "example_external_riichi.png"); plt.close(fig)


def fig_adaptation():
    """Before -> after 5-shot adaptation (with replay), per unseen dataset and classifier; mean of 3 seeds."""
    s = pd.read_csv(RES / "adaptation" / "adaptation_summary.csv")
    s = s[s.variant == "replay"]
    sets = [("rf_chinese", "Chinese tiles, other set\n(full pipeline)"), ("rf_riichi", "Japanese riichi tiles\n(full pipeline)"),
            ("camerash", "Web photos, many brands\n(single tiles)"), ("mahjong_soul", "Digital game tiles\n(single tiles)")]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    off = {"resnet50": -0.15, "dinov2": 0.15}
    for yi, (ds, lab) in enumerate(sets):
        for c in ("resnet50", "dinov2"):
            r = s[(s.dataset == ds) & (s.classifier == c)]
            if r.empty:
                continue
            r = r.iloc[0]; y = yi + off[c]
            b, a = r.acc_before * 100, r.acc_after * 100
            ax.annotate("", (a, y), (b, y), arrowprops=dict(arrowstyle="-|>", color=COLOR[c], lw=2, shrinkA=4, shrinkB=5))
            ax.scatter(b, y, s=60, facecolor="white", edgecolor=COLOR[c], linewidth=2, marker=MARK[c], zorder=3)
            ax.scatter(a, y, s=80, color=COLOR[c], edgecolor="white", linewidth=1.5, marker=MARK[c], zorder=4)
            ax.annotate(f"{b:.0f}", (b, y), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK2)
            ax.annotate(f"{a:.0f}", (a, y), xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(sets)), [l for _, l in sets], fontsize=9)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_xlim(40, 104)
    ax.set_xlabel("Tile accuracy on held-out data, % (hollow = deployed model, filled = after adaptation; mean of 3 seeds)")
    mj = s.groupby("classifier").agg(b=("mjod_before", "mean"), a=("mjod_after", "mean"))
    ax.set_title("5 labelled crops per class recover most of the lost accuracy", loc="left")
    note = "  ·  ".join(f"{LABEL[c].strip('+ ')}: {mj.loc[c, 'b']*100:.1f} → {mj.loc[c, 'a']*100:.1f} %"
                        for c in ("resnet50", "dinov2") if c in mj.index)
    ax.text(0, -0.22, f"Original tile set (MJOD test crops) after adapting, avg over sets: {note}", transform=ax.transAxes,
            fontsize=8.5, color=INK2)
    for c in ("resnet50", "dinov2"):
        ax.scatter([], [], color=COLOR[c], marker=MARK[c], s=60, label=LABEL[c].strip("+ "))
    ax.legend(loc="lower left", fontsize=9)
    fig.savefig(FIG / "adaptation_5shot.png"); plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    if (RES / "adaptation" / "adaptation_summary.csv").exists():
        fig_adaptation()
    if (RES / "external" / "detection_summary.csv").exists():
        s_all = pd.read_csv(RES / "end_to_end_summary.csv")
        fig_generalization(s_all[s_all.agnostic_nms]); fig_external_example()
    s = pd.read_csv(RES / "end_to_end_summary.csv")
    s = s[s.agnostic_nms]
    g = pd.read_csv(RES / "classifier_gain_bootstrap.csv")
    tp = pd.read_csv(RES / "tile_predictions_test.csv")
    best = s.sort_values("end_to_end_tile_accuracy", ascending=False).iloc[0]
    best_cls = best.classifier if best.classifier != "none" else "dinov2"
    fig_accuracy(s); fig_gain(g); fig_latency(s)
    fig_confusions(tp, best.detector, best_cls); fig_example(tp, best.detector, best_cls)
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
