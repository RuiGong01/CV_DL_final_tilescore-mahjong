"""Compare the saved full-data classifiers on Vicky's annotated selfie crops."""

import argparse
from functools import partial
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

from dinov2_classifier import SHARED_DIR, classify_dinov2_crops, load_dinov2, load_dinov2_finetuned, mc
from run_experiments import HERE


def evaluate(external_dir, output_dir=HERE, shared_dir=SHARED_DIR):
    external_dir, output_dir, shared_dir = map(Path, (external_dir, output_dir, shared_dir))
    meta = pd.read_csv(external_dir / "selfshot_crops_metadata.csv")
    if meta.empty or not meta["crop_id"].is_unique or not meta["label"].between(0, mc.NUM_CLASSES - 1).all():
        raise ValueError("External manifest must contain unique, valid labeled crops")
    models = {
        "dinov2_frozen_lr": (load_dinov2(output_dir / "models" / "dinov2_full.joblib"), classify_dinov2_crops),
        "resnet50_ft": (mc.load_classifier(shared_dir / "models" / "resnet50_full.pt"), mc.classify_crops),
    }
    tuned = output_dir / "models" / "dinov2_finetuned_full.pt"
    if tuned.is_file():
        models["dinov2_ft"] = (load_dinov2_finetuned(tuned), partial(mc.classify_crops, amp=False))
    tables, rows = [], []
    with tempfile.TemporaryDirectory(prefix="mahjong-selfshot-") as work:
        crops_root = mc.ensure_crops(external_dir / "selfshot_crops.zip", work)
        for name, (model, classify) in models.items():
            pred, conf = [], []
            for start in range(0, len(meta), 32):
                batch = []
                for rel in meta.rel_path.iloc[start:start + 32]:
                    with Image.open(crops_root / rel) as image:
                        batch.append(image.convert("RGB"))
                labels, probabilities = classify(model, batch, batch_size=32)
                pred.extend(labels)
                conf.extend(probabilities.max(1))
            table = meta[["crop_id", "file_name", "label"]].assign(model=name, pred=pred, conf=conf)
            tables.append(table)
            rows.append(dict(model=name, n_test=len(meta), n_classes=meta.label.nunique(),
                             **mc.compute_metrics(meta.label, np.asarray(pred))))

    results = output_dir / "results"
    results.mkdir(parents=True, exist_ok=True)
    predictions = pd.concat(tables, ignore_index=True)
    predictions.to_csv(results / "preds_external.csv", index=False)
    predictions[predictions.label.ne(predictions.pred)].sort_values(
        ["model", "conf"], ascending=[True, False]
    ).to_csv(results / "errors_external.csv", index=False)
    report = pd.DataFrame(rows)
    report["covered_codes"] = " ".join(mc.TENHOU_CODES[i] for i in sorted(meta.label.unique()))
    report.to_csv(results / "external_comparison.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external_dir", type=Path, help="Folder containing Vicky's selfshot crop ZIP and CSV")
    parser.add_argument("--output-dir", default=HERE, type=Path)
    parser.add_argument("--shared-dir", default=SHARED_DIR, type=Path)
    args = parser.parse_args()
    evaluate(args.external_dir, args.output_dir, args.shared_dir)
