"""Frozen DINOv2 features and the Task 2 single-tile inference interface."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import sys

import joblib
import numpy as np
from PIL import Image
import torch
from sklearn.pipeline import Pipeline

# TileScore copy of Ray's Task 2 module; only this import changed (relative import inside the core package).
SHARED_DIR = Path(__file__).resolve().parent
from . import mahjong_common as mc

ENCODER = "dinov2_vits14"
ENCODER_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
IMAGE_FEATURES = 384
WEIGHTS_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
)


@dataclass
class TileClassifier:
    backbone: torch.nn.Module
    head: Pipeline
    device: torch.device
    amp: bool


def select_device(device=None):
    if device is not None and str(device) != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_backbone(device, pretrained=True):
    model = torch.hub.load(
        f"facebookresearch/dinov2:{ENCODER_REVISION}",
        ENCODER,
        trust_repo=True,
        skip_validation=True,
        pretrained=pretrained,
    )
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode_images(backbone, images, device, amp=False):
    """Convert a normalized image batch into float32 CLS features."""
    images = images.to(device, non_blocking=(device.type == "cuda"))
    autocast = torch.autocast("cuda", dtype=torch.float16) if amp and device.type == "cuda" else nullcontext()
    with autocast:
        features = backbone.forward_features(images)["x_norm_clstoken"]
    return features.float().cpu().numpy()


def load_dinov2(path, device=None):
    """Load the full-data head and the pinned Meta backbone for inference."""
    bundle = joblib.load(path)
    expected = {
        "encoder": ENCODER,
        "encoder_revision": ENCODER_REVISION,
        "feature_dim": IMAGE_FEATURES,
        "common_version": mc.__version__,
        "tenhou_codes": mc.TENHOU_CODES,
        "img_size": mc.IMG_SIZE,
        "pad_ratio": mc.PAD_RATIO,
    }
    for key, value in expected.items():
        if bundle.get(key) != value:
            raise ValueError(f"Incompatible classifier bundle field {key!r}")

    head = bundle["pipeline"]
    if not np.array_equal(head.classes_, np.arange(mc.NUM_CLASSES)):
        raise ValueError("Classifier classes differ from the shared Tenhou order")
    if head.n_features_in_ != IMAGE_FEATURES:
        raise ValueError("Classifier was fitted on an incompatible feature dimension")
    device = select_device(device)
    return TileClassifier(load_backbone(device), head, device, bool(bundle["cuda_amp"]))


def classify_dinov2_crops(model, crops, batch_size=32):
    """Return ordered predicted indices [N] and probabilities [N, 34] for RGB crops."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(crops) == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, mc.NUM_CLASSES), dtype=np.float64)

    transform = mc.build_eval_transform()
    features = []
    for start in range(0, len(crops), batch_size):
        batch = crops[start:start + batch_size]
        images = [crop if isinstance(crop, Image.Image) else Image.fromarray(crop) for crop in batch]
        tensors = torch.stack([transform(image.convert("RGB")) for image in images])
        encoded = encode_images(model.backbone, tensors, model.device, model.amp)
        features.append(encoded)
    probabilities = model.head.predict_proba(np.concatenate(features))
    return probabilities.argmax(axis=1), probabilities


def build_finetuned_network(device, pretrained=True):
    """Return the trainable ViT and its 34-class PyTorch head."""
    backbone = load_backbone(device, pretrained=pretrained).requires_grad_(True)
    return torch.nn.Sequential(
        backbone, torch.nn.Linear(IMAGE_FEATURES, mc.NUM_CLASSES, device=device)
    )


def load_dinov2_finetuned(path, device=None):
    """Load the full-data fine-tuned checkpoint without downloading base weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "encoder": ENCODER,
        "encoder_revision": ENCODER_REVISION,
        "common_version": mc.__version__,
        "tenhou_codes": mc.TENHOU_CODES,
        "img_size": mc.IMG_SIZE,
        "pad_ratio": mc.PAD_RATIO,
    }
    for key, value in expected.items():
        if checkpoint["info"].get(key) != value:
            raise ValueError(f"Incompatible fine-tuned checkpoint field {key!r}")
    model = build_finetuned_network("cpu", pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.requires_grad_(False).eval().to(select_device(device))
