"""Train 10 DINOv2 linear probes on Vicky's fixed crop manifests and evaluate them."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile
import time
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dinov2_classifier import (
    ENCODER, ENCODER_REVISION, IMAGE_FEATURES, SHARED_DIR, WEIGHTS_URL,
    encode_images, load_backbone, mc, select_device,
)

HERE = Path(__file__).resolve().parent
MODEL = "dinov2_frozen_lr"
BUDGETS = {"1": 34, "5": 170, "10": 340, "all": 10440}
SPLIT_COUNTS = {"train": 10440, "valid": 2902, "test": 1694}
EXPERIMENTS = [(k, seed) for k in ("1", "5", "10") for seed in range(3)] + [("all", 0)]
METRICS = ["top1", "macro_f1"]
MATCHED_FEWSHOT_STEM = "dinov2_finetuned_fewshot_matched"
MATCHED_FEWSHOT_MODEL = "dinov2_ft_fewshot_matched"
BASELINE_MODELS = ["resnet50_frozen_lr", "resnet50_ft"]
PACKAGES = ["torch", "torchvision", "numpy", "pandas", "pillow", "scipy", "scikit-learn",
            "joblib", "tqdm", "matplotlib", "threadpoolctl"]


def read_data(shared_dir):
    meta = pd.read_csv(shared_dir / "crops_metadata.csv", dtype={"crop_id": str, "file_name": str})
    splits = pd.read_csv(shared_dir / "kshot_splits.csv", dtype={"crop_id": str})
    if meta["split"].value_counts().to_dict() != SPLIT_COUNTS:
        raise ValueError("Unexpected crop totals for the official dataset")
    if not meta["crop_id"].is_unique:
        raise ValueError("crop_id must be unique")
    if not meta["label"].between(0, mc.NUM_CLASSES - 1).all():
        raise ValueError("Tile index out of range")
    if not meta["label"].map(dict(enumerate(mc.TENHOU_CODES))).equals(meta["code"]):
        raise ValueError("Crop labels disagree with the shared Tenhou codes")
    if (meta.groupby("file_name")["split"].nunique() > 1).any():
        raise ValueError("A source photo filename appears in multiple splits")
    if not meta.groupby("split")["label"].nunique().eq(mc.NUM_CLASSES).all():
        raise ValueError("Each official split must cover all 34 classes")

    train = meta[meta["split"].eq("train")].reset_index(drop=True)
    test = meta[meta["split"].eq("test")].reset_index(drop=True)
    if len(splits) != 3 * BUDGETS["10"] or set(splits["seed"]) != {0, 1, 2}:
        raise ValueError("Unexpected size or seeds in the k-shot manifest")
    joined = splits.merge(train[["crop_id", "label"]], on="crop_id", how="left", suffixes=("", "_train"))
    if not joined["label"].eq(joined["label_train"]).all():
        raise ValueError("K-shot manifest references a missing or mislabeled training crop")
    for k, seed in EXPERIMENTS[:-1]:
        ids = mc.kshot_ids(splits, int(k), seed)
        subset = train[train["crop_id"].isin(ids)]
        counts = subset["label"].value_counts().reindex(range(mc.NUM_CLASSES), fill_value=0)
        if not counts.eq(int(k)).all():
            raise ValueError(f"Incomplete or duplicated class samples for {k}-shot seed {seed}")
    return meta, train, test, splits


def cache_info(device, amp):
    return {
        "encoder": ENCODER,
        "encoder_revision": ENCODER_REVISION,
        "torch": version("torch"),
        "torchvision": version("torchvision"),
        "pillow": version("pillow"),
        "device_type": device.type,
        "cuda_amp": amp,
        "shared_preprocessing_sha256": hashlib.sha256(Path(mc.__file__).read_bytes()).hexdigest(),
    }


def crop_archive_id(archive, meta):
    """Fingerprint the shared archive and verify every required crop is present."""
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive) as source:
        for rel in meta["rel_path"]:
            entry = source.getinfo(f"crops/{rel}")
            digest.update(f"{entry.filename}\t{entry.CRC}\t{entry.file_size}\n".encode())
    return digest.hexdigest()


def feature_fingerprint(info, frame):
    digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode())
    digest.update(frame[["crop_id", "label", "rel_path"]].to_csv(index=False).encode())
    return digest.hexdigest()


def read_cached_features(path, expected_ids, fingerprint):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as cache:
            features = cache["features"]
            if (cache["fingerprint"].item() == fingerprint
                    and np.array_equal(cache["crop_id"], expected_ids)
                    and features.shape == (len(expected_ids), IMAGE_FEATURES)
                    and features.dtype == np.float32 and np.isfinite(features).all()):
                return features
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        pass
    return None


def extract_features(backbone, frame, crops_root, device, amp, batch_size, workers, label):
    dataset = mc.CropDataset(frame, crops_root, mc.build_eval_transform())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
                        pin_memory=device.type == "cuda")
    batches = [encode_images(backbone, images, device, amp)
               for images, _ in tqdm(loader, desc=f"{label} CLS features", mininterval=3)]
    features = np.concatenate(batches)
    if features.shape != (len(frame), IMAGE_FEATURES) or not np.isfinite(features).all():
        raise ValueError(f"Invalid CLS feature matrix for {label}")
    return features


def write_cache(path, features, ids, key):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        np.savez(temp_path, features=features, crop_id=ids, fingerprint=key)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def check_predictions(test, runs, predictions, experiments=EXPERIMENTS):
    """Require complete test coverage and independently recompute both stored metrics."""
    if list(runs[["k", "seed"]].itertuples(index=False, name=None)) != list(experiments):
        raise ValueError("DINOv2 results must contain exactly the planned runs")
    measured = runs.set_index(["k", "seed"])
    truth = test.set_index("crop_id")["label"]
    if set(predictions.groupby(["k", "seed"]).groups) != set(experiments):
        raise ValueError("The prediction file must cover exactly the planned runs")
    for key, rows in predictions.groupby(["k", "seed"], sort=False):
        by_id = rows.set_index("crop_id")
        if len(by_id) != len(truth) or not by_id.index.is_unique or set(by_id.index) != set(truth.index):
            raise ValueError(f"Prediction coverage mismatch for {key}")
        aligned = by_id.reindex(truth.index)
        if not np.array_equal(aligned["label"], truth):
            raise ValueError(f"Prediction labels disagree with the test manifest for {key}")
        if not aligned["pred"].between(0, mc.NUM_CLASSES - 1).all():
            raise ValueError(f"Prediction index out of range for {key}")
        if not aligned["conf"].between(0, 1).all() or measured.loc[key, "n_train"] != BUDGETS[key[0]]:
            raise ValueError(f"Invalid confidence or training budget for {key}")
        metrics = mc.compute_metrics(truth, aligned["pred"])
        for metric in METRICS:
            if not np.isclose(metrics[metric], measured.loc[key, metric], rtol=0, atol=1e-12):
                raise ValueError(f"{metric} differs from recomputed value for {key}")


def summarize(shared_dir, runs, results_dir):
    baseline = pd.read_csv(shared_dir / "results" / "task2_resnet_results.csv", dtype={"k": str})
    baseline = baseline[baseline["model"].isin(BASELINE_MODELS)]
    expected = {(model, k, seed, BUDGETS[k]) for model in BASELINE_MODELS for k, seed in EXPERIMENTS}
    observed = set(baseline[["model", "k", "seed", "n_train"]].itertuples(index=False, name=None))
    if observed != expected or len(baseline) != len(expected):
        raise ValueError("Baseline CSV cannot be paired with the planned runs")
    comparators = [baseline[runs.columns], runs]
    fine_path = results_dir / "dinov2_finetuned_runs.csv"
    if fine_path.is_file():
        fine_tuned = pd.read_csv(fine_path, dtype={"k": str})
        expected_finetuning = {("dinov2_ft", k, seed, BUDGETS[k]) for k, seed in EXPERIMENTS}
        keys = set(fine_tuned[["model", "k", "seed", "n_train"]].itertuples(index=False, name=None))
        if keys != expected_finetuning or len(fine_tuned) != len(expected_finetuning):
            raise ValueError("Fine-tuned DINOv2 CSV does not contain the ten planned runs")
        if not fine_tuned[METRICS].apply(lambda col: col.between(0, 1)).all().all():
            raise ValueError("Fine-tuned DINOv2 metrics must be finite and within [0, 1]")
        fine_tuned = fine_tuned[runs.columns].copy()
        fine_tuned["train_protocol"] = np.where(
            fine_tuned["k"].eq("all"), "5 epochs, batch 64", "140 steps, batch 24")
        matched_path = results_dir / f"{MATCHED_FEWSHOT_STEM}_runs.csv"
        if matched_path.is_file():
            matched = pd.read_csv(matched_path, dtype={"k": str})
            expected_matched = {(MATCHED_FEWSHOT_MODEL, k, seed, BUDGETS[k])
                                for k, seed in EXPERIMENTS if k != "all"}
            keys = set(matched[["model", "k", "seed", "n_train"]].itertuples(index=False, name=None))
            if keys != expected_matched or len(matched) != len(expected_matched):
                raise ValueError("Matched-budget DINOv2 CSV must contain the nine few-shot runs")
            if not matched[METRICS].apply(lambda col: col.between(0, 1)).all().all():
                raise ValueError("Matched-budget DINOv2 metrics must be finite and within [0, 1]")
            # Use the matched few-shot scores and retain the original full-data score.
            matched = matched[runs.columns].assign(model="dinov2_ft", train_protocol="400 steps, batch 32")
            fine_tuned = pd.concat([matched, fine_tuned[fine_tuned["k"].eq("all")]], ignore_index=True)
        comparators.append(fine_tuned)
    data = pd.concat(comparators, ignore_index=True)
    resnet_tuned = data["model"].eq("resnet50_ft")
    data.loc[resnet_tuned & data["k"].eq("all"), "train_protocol"] = "12 epochs, batch 64"
    data.loc[resnet_tuned & data["k"].ne("all"), "train_protocol"] = "400 steps, batch 32"
    data.loc[data["model"].isin(["resnet50_frozen_lr", "dinov2_frozen_lr"]), "train_protocol"] = "frozen + logistic regression"
    groups = data.groupby(["model", "k", "n_train", "train_protocol"], sort=False)
    summary = groups.agg(n_runs=("seed", "size"), top1_mean=("top1", "mean"), top1_std=("top1", "std"),
                         macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std")).reset_index()
    data.to_csv(results_dir / "task2_comparison_runs.csv", index=False)
    summary.to_csv(results_dir / "task2_comparison_summary.csv", index=False)
    return summary


def run(shared_dir=SHARED_DIR, output_dir=HERE, extract_dir=None, device=None, batch_size=32,
        workers=0, cuda_amp=True):
    shared_dir, output_dir = Path(shared_dir), Path(output_dir)
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers must be nonnegative")
    device = select_device(device)
    amp = cuda_amp and device.type == "cuda"
    meta, train, test, splits = read_data(shared_dir)
    out = {name: output_dir / name for name in ("cache", "results", "models")}
    for directory in out.values():
        directory.mkdir(parents=True, exist_ok=True)
    archive = shared_dir / "crops.zip"
    identity = crop_archive_id(archive, meta)
    info = cache_info(device, amp)
    info["crop_archive_id"] = identity
    info["batch_size"] = batch_size
    extract_dir = Path(extract_dir or (Path(tempfile.gettempdir()) / "mahjong_task2")) / identity[:16]
    crops_root = mc.ensure_crops(archive, extract_dir)
    print(f"{device} | batch {batch_size} | CUDA AMP {amp} | {len(train)} train / {len(test)} test", flush=True)

    backbone = None
    matrices, feature_seconds = {}, {}
    for name, frame in [("train", train), ("test", test)]:
        ids = frame["crop_id"].to_numpy(dtype=str)
        key = feature_fingerprint(info, frame)
        path = out["cache"] / f"{name}_{key[:16]}.npz"
        features = read_cached_features(path, ids, key)
        feature_seconds[name] = None
        if features is None:
            if backbone is None:
                backbone = load_backbone(device)
            start = time.perf_counter()
            features = extract_features(backbone, frame, crops_root, device, amp, batch_size, workers, name)
            feature_seconds[name] = time.perf_counter() - start
            write_cache(path, features, ids, key)
        else:
            print(f"Reusing {name} CLS features", flush=True)
        matrices[name] = features
    del backbone

    indices = pd.Series(np.arange(len(train)), index=train["crop_id"])
    train_labels, test_labels = train["label"].to_numpy(), test["label"].to_numpy()
    rows, predictions, fit_seconds = [], [], {}
    with threadpool_limits(limits=4):
        for k, seed in EXPERIMENTS:
            selection = indices.to_numpy() if k == "all" else indices.loc[
                mc.kshot_ids(splits, int(k), seed)
            ].to_numpy()
            head = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            start = time.perf_counter()
            head.fit(matrices["train"][selection], train_labels[selection])
            fit_seconds[f"{k}/{seed}"] = time.perf_counter() - start
            probability = head.predict_proba(matrices["test"])
            pred = head.classes_[probability.argmax(axis=1)]
            metrics = mc.compute_metrics(test_labels, pred)
            rows.append(dict(model=MODEL, k=k, seed=seed, n_train=len(selection), **metrics))
            predictions.append(test[["crop_id", "image_id", "label"]].assign(
                k=k, seed=seed, pred=pred, conf=probability.max(axis=1)
            ))
            print(f"{k:>3} seed {seed} | Top-1 {metrics['top1']:.4f} | Macro-F1 {metrics['macro_f1']:.4f}", flush=True)

    runs = pd.DataFrame(rows)
    preds = pd.concat(predictions, ignore_index=True)
    check_predictions(test, runs, preds)
    runs.to_csv(out["results"] / "dinov2_runs.csv", index=False)
    preds.to_csv(out["results"] / "dinov2_test_predictions.csv", index=False)
    summary = summarize(shared_dir, runs, out["results"])
    bundle_info = {
        "encoder": ENCODER, "encoder_revision": ENCODER_REVISION, "weights_url": WEIGHTS_URL,
        "feature_dim": IMAGE_FEATURES, "tenhou_codes": mc.TENHOU_CODES, "img_size": mc.IMG_SIZE,
        "pad_ratio": mc.PAD_RATIO, "common_version": mc.__version__, "cuda_amp": amp,
        "classifier": {"scaler": "StandardScaler", "type": "LogisticRegression", "C": 1.0, "max_iter": 3000},
        "n_train": len(train), "n_test": len(test), "device": str(device),
        "python": platform.python_version(), "packages": {package: version(package) for package in PACKAGES},
        "feature_seconds": feature_seconds, "fit_seconds": fit_seconds, "batch_size": batch_size,
        "crop_archive_id": identity,
    }
    if device.type == "cuda":
        bundle_info["hardware"] = torch.cuda.get_device_name(device)
    else:
        bundle_info["hardware"] = platform.platform()
    joblib.dump(dict(bundle_info, pipeline=head), out["models"] / "dinov2_full.joblib", compress=3)
    (out["models"] / "dinov2_full.json").write_text(json.dumps(bundle_info, indent=2) + "\n")
    return summary, crops_root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-dir", type=Path, default=SHARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--extract-dir", type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-cuda-amp", action="store_true")
    args = parser.parse_args()
    run(args.shared_dir, args.output_dir, args.extract_dir, args.device, args.batch_size,
        args.workers, cuda_amp=not args.no_cuda_amp)
