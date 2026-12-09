"""Reload the saved classifier in a fresh process and reproduce official predictions."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from dinov2_classifier import SHARED_DIR, classify_dinov2_crops, load_dinov2, load_dinov2_finetuned, mc
from run_experiments import HERE, check_predictions, crop_archive_id, read_data


def verify(output_dir=HERE, shared_dir=SHARED_DIR, extract_dir=None, device=None, finetuned=False):
    output_dir, shared_dir = Path(output_dir), Path(shared_dir)
    results = output_dir / "results"
    meta, _, test, _ = read_data(shared_dir)
    archive = shared_dir / "crops.zip"
    archive_id = crop_archive_id(archive, meta)
    extract_dir = Path(extract_dir or (Path(tempfile.gettempdir()) / "mahjong_task2")) / archive_id[:16]
    crops_root = mc.ensure_crops(archive, extract_dir)
    stem = "dinov2_finetuned" if finetuned else "dinov2"
    runs = pd.read_csv(results / f"{stem}_runs.csv", dtype={"k": str})
    stored = pd.read_csv(results / f"{stem}_test_predictions.csv", dtype={"k": str})
    check_predictions(test, runs, stored)
    expected = stored[stored.k.eq("all")].set_index("crop_id").loc[test.crop_id]
    if finetuned:
        model = load_dinov2_finetuned(output_dir / "models" / "dinov2_finetuned_full.pt", device=device)
        info = json.loads((output_dir / "models" / "dinov2_finetuned_info.json").read_text())
        batch_size = info["eval_batch_size"]

        def classify(batch):
            return mc.classify_crops(model, batch, batch_size=batch_size, amp=False)

        active_device = next(model.parameters()).device
    else:
        model = load_dinov2(output_dir / "models" / "dinov2_full.joblib", device=device)
        info = json.loads((output_dir / "models" / "dinov2_full.json").read_text())
        batch_size = info["batch_size"]

        def classify(batch):
            return classify_dinov2_crops(model, batch, batch_size=batch_size)

        active_device = model.device
    pred, confidence = [], []
    with threadpool_limits(limits=4):
        for start in tqdm(range(0, len(test), batch_size), desc="Reloaded inference"):
            paths = test.rel_path.iloc[start:start + batch_size]
            batch = []
            for rel in paths:
                with Image.open(crops_root / rel) as image:
                    batch.append(image.convert("RGB"))
            indices, probabilities = classify(batch)
            if probabilities.shape != (len(batch), mc.NUM_CLASSES) or not np.allclose(probabilities.sum(1), 1):
                raise ValueError("Invalid probability output")
            pred.extend(indices)
            confidence.extend(probabilities.max(axis=1))

        empty_indices, empty_prob = classify([])
        if empty_indices.shape != (0,) or empty_prob.shape != (0, mc.NUM_CLASSES):
            raise ValueError("Invalid empty batch interface")

        benchmark_crops = []
        for rel in test.rel_path.iloc[:14]:
            with Image.open(crops_root / rel) as image:
                benchmark_crops.append(image.convert("RGB"))
        for _ in range(3):
            classify(benchmark_crops)
        timing_ms = []
        for _ in range(10):
            start = time.perf_counter()
            classify(benchmark_crops)
            timing_ms.append(1000 * (time.perf_counter() - start))

    difference = float(np.max(np.abs(np.asarray(confidence) - expected.conf.to_numpy())))
    agreement = int(np.sum(np.asarray(pred) == expected.pred.to_numpy()))
    report = dict(
        device=str(active_device), n_test=len(test), matching_classifications=agreement,
        max_confidence_difference=difference, inference_batch_size=batch_size,
        benchmark_n_crops=14, benchmark_repetitions=10,
        benchmark_median_ms=float(np.median(timing_ms)),
        **mc.compute_metrics(test.label, pred),
    )
    filename = "handoff_verification_finetuned.json" if finetuned else "handoff_verification.json"
    (results / filename).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if agreement != len(test) or difference > 1e-5:
        raise ValueError("Reloaded inference differs from the saved evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=HERE, type=Path)
    parser.add_argument("--shared-dir", default=SHARED_DIR, type=Path)
    parser.add_argument("--extract-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--finetuned", action="store_true")
    args = parser.parse_args()
    verify(args.output_dir, args.shared_dir, args.extract_dir, args.device, args.finetuned)
