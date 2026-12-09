"""Create figures and tables from the official Task 2 evaluation files."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from dinov2_classifier import SHARED_DIR, mc
from run_experiments import EXPERIMENTS, MATCHED_FEWSHOT_STEM, check_predictions, summarize

HERE = Path(__file__).resolve().parent
ORDER = ["resnet50_frozen_lr", "resnet50_ft", "dinov2_frozen_lr", "dinov2_ft"]
DISPLAY = {
    "resnet50_frozen_lr": "Frozen ResNet-50 + LR",
    "resnet50_ft": "Fine-tuned ResNet-50",
    "dinov2_frozen_lr": "Frozen DINOv2 + LR",
    "dinov2_ft": "Fine-tuned DINOv2",
}
STYLES = {
    "resnet50_frozen_lr": ("#777777", ":", "s"),
    "resnet50_ft": ("#242424", "--", "^"),
    "dinov2_frozen_lr": ("#537A71", "-.", "o"),
    "dinov2_ft": ("#1F6F5F", "-", "D"),
}
BUDGETS = ["1", "5", "10", "all"]
INK = "#111111"
TEAL = "#1F6F5F"
GRID = "#E8E8E5"

plt.rcParams.update({
    "font.family": ["DejaVu Sans"],
    "font.size": 9,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#777777",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(figure, stem, vector=True):
    figure.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    if vector:
        figure.savefig(stem.with_suffix(".svg"), facecolor="white")
    plt.close(figure)


def label_efficiency(summary, path):
    order = [model for model in ORDER if summary.model.eq(model).any()]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.18), sharey=True)
    fig.subplots_adjust(left=.093, right=.981, bottom=.318, top=.89, wspace=.135)
    for ax, metric, title in zip(axes, ("top1", "macro_f1"), ("Top-1 accuracy", "Macro-F1")):
        for model in order:
            data = summary[summary.model.eq(model)].set_index("k").loc[BUDGETS]
            color, line, marker = STYLES[model]
            values = 100 * data[f"{metric}_mean"].to_numpy()
            spread = 100 * data[f"{metric}_std"].to_numpy()
            ax.plot(range(4), values, color=color, linestyle=line, marker=marker,
                    linewidth=1.8 if model == order[-1] else 1.25, markersize=4.8,
                    label=DISPLAY[model])
            ax.errorbar(range(3), values[:3], yerr=spread[:3], color=color,
                        fmt="none", capsize=2.7, elinewidth=0.9)
        ax.set_title(title, loc="left", fontsize=10, weight="semibold", pad=8)
        ax.set(xlim=(-.18, 3.18), ylim=(0, 104))
        ax.set_xticks(range(4), ["1-shot", "5-shot", "10-shot", "All"])
        ax.set_yticks(np.arange(0, 101, 20), [f"{x}%" for x in range(0, 101, 20)])
        ax.grid(axis="y", color=GRID, linewidth=.7)
        ax.set_axisbelow(True)
    fig.text(.52, .183, "Labeled crops per class", ha="center", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(.52, .025),
               frameon=False, fontsize=8.5, columnspacing=1.6)
    save(fig, path)


def confusions(predictions, output_dir, suffix=""):
    codes = mc.TENHOU_CODES
    labels = np.arange(mc.NUM_CLASSES)
    fig = plt.figure(figsize=(7, 3.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, .045], wspace=.28,
                          left=.075, right=.937, top=.865, bottom=.19)
    axes = [fig.add_subplot(gs[0, i]) for i in range(2)]
    cmap = LinearSegmentedColormap.from_list("tile_recall", ["#FFFFFF", "#A1C5BB", TEAL])
    pair_tables = []
    for ax, k, title, budget_suffix in zip(
        axes, ("5", "all"), ("5-shot, seed 0", "All training crops"), ("5shot_seed0", "all")
    ):
        run = predictions[predictions.k.eq(k) & predictions.seed.eq(0)]
        count = confusion_matrix(run.label, run.pred, labels=labels)
        pd.DataFrame(count, index=codes, columns=codes).rename_axis("true_code").to_csv(
            output_dir / "results" / f"confusion_matrix{suffix}_{budget_suffix}.csv")
        p, r, f1, support = precision_recall_fscore_support(
            run.label, run.pred, labels=labels, zero_division=0)
        pd.DataFrame(dict(code=codes, precision=p, recall=r, f1=f1, n_test=support)).to_csv(
            output_dir / "results" / f"per_class{suffix}_{budget_suffix}.csv", index=False)
        pairs = pd.DataFrame(
            [(codes[i], codes[j], int(count[i, j])) for i, j in zip(*np.nonzero(count)) if i != j],
            columns=["true_code", "pred_code", "count"],
        ).sort_values(["count", "true_code", "pred_code"], ascending=[False, True, True])
        pair_tables.append(pairs.assign(k=k, seed=0))
        rates = count / count.sum(axis=1, keepdims=True)
        plot = ax.imshow(rates, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        tick_positions = [0, 4, 8, 12, 16, 20, 24, 28, 33]
        ax.set_xticks(tick_positions, [codes[i] for i in tick_positions], rotation=90)
        ax.set_yticks(tick_positions, [codes[i] for i in tick_positions])
        ax.tick_params(axis="both", which="both", length=0, labelsize=8)
        ax.set_title(title, loc="left", fontsize=10, weight="semibold", pad=9)
        ax.set_xlabel("Predicted tile", fontsize=9)
        for boundary in (8.5, 17.5, 26.5):
            ax.axhline(boundary, color="#A9AEAB", linewidth=.55)
            ax.axvline(boundary, color="#A9AEAB", linewidth=.55)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#D0D2D0")
    axes[0].set_ylabel("Reference tile", fontsize=9)
    colorbar = fig.colorbar(plot, cax=fig.add_subplot(gs[0, 2]), ticks=[0, .5, 1], format=lambda v, _: f"{v:.0%}")
    colorbar.ax.tick_params(labelsize=8, length=2)
    colorbar.set_label("Share of reference class", fontsize=8)
    pd.concat(pair_tables, ignore_index=True).to_csv(output_dir / "results" / f"confusion_pairs{suffix}.csv", index=False)
    save(fig, output_dir / "figures" / f"confusion_matrices{suffix}")


def error_examples(predictions, meta, crops_root, output_dir):
    """Choose six distinct high-confidence errors per budget for review."""
    errors = predictions[predictions.label.ne(predictions.pred) & predictions.seed.eq(0)]
    selected, seen = [], set()
    for k in ("5", "all"):
        ranked = errors[errors.k.eq(k)].sort_values(["conf", "crop_id"], ascending=[False, True])
        group = ranked[~ranked.crop_id.isin(seen)].head(6)
        selected.append(group)
        seen.update(group.crop_id)
    examples = pd.concat(selected).merge(meta[["crop_id", "rel_path", "file_name"]], on="crop_id", validate="many_to_one")
    examples["reference_code"] = examples.label.map(dict(enumerate(mc.TENHOU_CODES)))
    examples["predicted_code"] = examples.pred.map(dict(enumerate(mc.TENHOU_CODES)))
    examples.to_csv(output_dir / "results" / "reviewed_error_examples.csv", index=False)

    fig, axes = plt.subplots(2, 6, figsize=(7, 3.25))
    fig.subplots_adjust(left=.02, right=.98, top=.82, bottom=.04, wspace=.19, hspace=.88)
    labels = ["5-shot, seed 0", "All training crops"]
    for row, k in enumerate(("5", "all")):
        group = examples[examples.k.eq(k)]
        for ax in axes[row]:
            ax.axis("off")
        for ax, record in zip(axes[row], group.itertuples()):
            with Image.open(crops_root / record.rel_path) as crop:
                ax.imshow(ImageOps.pad(crop.convert("RGB"), (256, 256), color="white"))
            confidence = ">99.99%" if record.conf > .9999 else f"{record.conf:.2%}"
            ax.set_title(f"{record.reference_code} → {record.predicted_code}\n{confidence}",
                         fontsize=8, pad=4, linespacing=1.2)
        y = .97 if row == 0 else .49
        fig.text(.02, y, labels[row], fontsize=9.5, fontweight="semibold", va="top")
    save(fig, output_dir / "figures" / "error_examples", vector=False)


def make_figures(output_dir, crops_root, shared_dir=SHARED_DIR):
    output_dir, crops_root, shared_dir = map(Path, (output_dir, crops_root, shared_dir))
    results = output_dir / "results"
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    frozen_runs = pd.read_csv(results / "dinov2_runs.csv", dtype={"k": str})
    summary = summarize(shared_dir, frozen_runs, results)
    predictions = pd.read_csv(results / "dinov2_test_predictions.csv", dtype={"k": str})
    meta = pd.read_csv(shared_dir / "crops_metadata.csv")
    meta.groupby(["split", "label", "code"], sort=True).size().rename("n_crops").reset_index().to_csv(
        results / "class_counts.csv", index=False)
    label_efficiency(summary, output_dir / "figures" / "label_efficiency")
    confusions(predictions, output_dir)
    fine_tuned_path = results / "dinov2_finetuned_test_predictions.csv"
    if fine_tuned_path.is_file():
        fine_tuned = pd.read_csv(fine_tuned_path, dtype={"k": str})
        matched_runs_path = results / f"{MATCHED_FEWSHOT_STEM}_runs.csv"
        if matched_runs_path.is_file():
            matched_runs = pd.read_csv(matched_runs_path, dtype={"k": str})
            matched_preds = pd.read_csv(results / f"{MATCHED_FEWSHOT_STEM}_test_predictions.csv",
                                        dtype={"k": str})
            check_predictions(meta[meta["split"].eq("test")], matched_runs, matched_preds,
                              [(k, seed) for k, seed in EXPERIMENTS if k != "all"])
            fine_tuned = pd.concat([matched_preds, fine_tuned[fine_tuned["k"].eq("all")]], ignore_index=True)
        confusions(fine_tuned, output_dir, suffix="_finetuned")
    error_examples(predictions, meta, crops_root, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops-root", required=True, type=Path)
    parser.add_argument("--output-dir", default=HERE, type=Path)
    parser.add_argument("--shared-dir", default=SHARED_DIR, type=Path)
    args = parser.parse_args()
    make_figures(args.output_dir, args.crops_root, args.shared_dir)
