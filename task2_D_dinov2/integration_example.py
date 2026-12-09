"""Use a teammate's trained detector to feed real boxes to the DINOv2 classifier."""

import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch

from dinov2_classifier import classify_dinov2_crops, load_dinov2, load_dinov2_finetuned, mc

HERE = Path(__file__).resolve().parent


def detector_boxes(detector, weights, image, threshold):
    if detector == "yolo":
        from ultralytics import YOLO

        detected = YOLO(str(weights)).predict(image, imgsz=640, conf=threshold,
                                              max_det=300, device="cpu", verbose=False)[0].boxes
        return detected.xyxy.cpu().numpy(), detected.conf.cpu().numpy()
    from rfdetr import RFDETR

    detected = RFDETR.from_checkpoint(str(weights), device="cpu").predict(image, threshold=threshold)
    return detected.xyxy, detected.confidence


def classify_photo(image, boxes, model, classify=classify_dinov2_crops):
    """Apply the shared crop operation to detector xyxy boxes on the upright image."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    if not np.isfinite(boxes).all():
        raise ValueError("Detection boxes must have finite pixel coordinates")
    boxes = np.clip(boxes, 0, [image.width, image.height, image.width, image.height])
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Each detection box must have positive area on the image")
    crops = [mc.crop_tile(image, box) for box in boxes]
    indices, probabilities = classify(model, crops)
    codes = [mc.TENHOU_CODES[idx] for idx in indices]
    return codes, probabilities


def demo(detector, weights, photo, output, threshold=.25, device=None, finetuned=False):
    image = mc.load_image(photo)
    boxes, scores = detector_boxes(detector, weights, image, threshold)
    if len(boxes) == 0:
        raise ValueError("This example requires at least one detection on the supplied photo")
    if finetuned:
        model = load_dinov2_finetuned(HERE / "models" / "dinov2_finetuned_full.pt", device=device)
        classify = partial(mc.classify_crops, batch_size=32, amp=False)
        active_device = next(model.parameters()).device
    else:
        model = load_dinov2(HERE / "models" / "dinov2_full.joblib", device=device)
        classify = classify_dinov2_crops
        active_device = model.device
    codes, probabilities = classify_photo(image, boxes, model, classify)
    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Invalid probability distribution")
    result = {
        "photo": Path(photo).name, "image_size": list(image.size), "checkpoint": Path(weights).name,
        "detector": detector, "detector_device": "cpu",
        "detector_package_version": version("ultralytics" if detector == "yolo" else "rfdetr"),
        "score_threshold": threshold, "classifier_device": str(active_device), "n_boxes": len(boxes),
        "classifier": "dinov2_ft" if finetuned else "dinov2_frozen_lr",
        "torch_version": str(torch.__version__), "hand_string": mc.to_hand_string(codes),
        "detections": [
            {"xyxy": box.tolist(), "detector_score": float(score), "tile": code,
             "classifier_confidence": float(prob.max())}
            for box, score, code, prob in zip(boxes, scores, codes, probabilities, strict=True)
        ],
    }
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"{detector}: {len(boxes)} boxes to {len(codes)} tile codes on {Path(photo).name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=["yolo", "rfdetr"], required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.25)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--finetuned", action="store_true")
    args = parser.parse_args()
    demo(args.detector, args.weights, args.photo, args.output, args.threshold, args.device, args.finetuned)
