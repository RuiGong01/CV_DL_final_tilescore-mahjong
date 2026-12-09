"""Train and evaluate a separate 12-epoch full-data DINOv2 checkpoint."""

import argparse
import json
from pathlib import Path
import tempfile

import pandas as pd
import torch
from torch.utils.data import DataLoader

from dinov2_classifier import SHARED_DIR, load_dinov2_finetuned, mc, select_device
from finetune_dinov2 import EVAL_BATCH_SIZE, finetuning_info, predict, train_one, write_atomic
from run_experiments import HERE, METRICS, check_predictions, crop_archive_id, read_data

SEED = 0
EPOCHS = 12
TRAIN_BATCH_SIZE = 64
EXPERIMENT = [("all", SEED)]


def read_baselines(shared_dir, test):
    original = pd.read_csv(HERE / "results/dinov2_finetuned_runs.csv", dtype={"k": str})
    original_predictions = pd.read_csv(
        HERE / "results/dinov2_finetuned_test_predictions.csv", dtype={"k": str})
    original = original[original.k.eq("all")]
    check_predictions(test, original, original_predictions[original_predictions.k.eq("all")],
                      EXPERIMENT)

    vicky = pd.read_csv(shared_dir / "results/task2_resnet_results.csv", dtype={"k": str})
    vicky = vicky[vicky.model.eq("resnet50_ft") & vicky.k.eq("all")]
    vicky_predictions = pd.read_csv(shared_dir / "results/preds_test_resnet50_full.csv").assign(
        k="all", seed=SEED)
    check_predictions(test, vicky, vicky_predictions, EXPERIMENT)
    return original.iloc[0], vicky.iloc[0]


def eval_loader(frame, crops, device, workers):
    return DataLoader(
        mc.CropDataset(frame, crops, mc.build_eval_transform()),
        batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=workers,
        persistent_workers=workers > 0, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(SEED),
    )


def train_and_record(train, valid, crops, device, workers, info, output_dir):
    validation_loader = eval_loader(valid, crops, device, workers)
    history = []

    def record_epoch(model, log):
        labels, _ = predict(model, validation_loader, device)
        scores = mc.compute_metrics(valid.label, labels)
        row = dict(epoch=log["epoch"], train_loss=log["loss"], n_valid=len(valid),
                   val_top1=scores["top1"], val_macro_f1=scores["macro_f1"])
        history.append(row)
        write_atomic(output_dir / "validation_history.csv",
                     lambda path: pd.DataFrame(history).to_csv(path, index=False), ".csv")
        print(f"Epoch {row['epoch']:02d}/{EPOCHS} | loss {row['train_loss']:.4f} | "
              f"validation Top-1 {row['val_top1']:.4%} | Macro-F1 {row['val_macro_f1']:.4%}",
              flush=True)

    model, stats = train_one(train, crops, device, "all", SEED, workers, info["recipe"],
                             on_epoch_end=record_epoch)
    step_count = len(train) // TRAIN_BATCH_SIZE
    if (stats["optimizer_steps"] != EPOCHS * step_count or stats["warmup_steps"] != step_count
            or [row["epoch"] for row in history] != list(range(1, EPOCHS + 1))):
        raise ValueError("The 12-epoch run did not match the planned training and validation schedule")
    return {
        "state_dict": {name: param.detach().cpu() for name, param in model.state_dict().items()},
        "info": dict(info, epoch=EPOCHS, training=stats, validation=history),
    }


def run_full_12_epochs(shared_dir, output_dir, device, workers):
    device = select_device(device)
    meta, train, test, _ = read_data(shared_dir)
    valid = meta[meta.split.eq("valid")].reset_index(drop=True)
    original, vicky = read_baselines(shared_dir, test)

    archive = shared_dir / "crops.zip"
    identity = crop_archive_id(archive, meta)
    crops = mc.ensure_crops(archive, Path(tempfile.gettempdir()) / "mahjong_task2" / identity[:16])
    original_info = json.loads((HERE / "models/dinov2_finetuned_info.json").read_text())
    recipe = dict(original_info["recipe"], full_epochs=EPOCHS, full_batch_size=TRAIN_BATCH_SIZE,
                  full_warmup_epochs=1)
    info = dict(finetuning_info(identity, shared_dir / "kshot_splits.csv", device, workers, recipe),
                seed=SEED, n_train=len(train), n_valid=len(valid), n_test=len(test))
    for key in ("encoder_revision", "weights_url", "crop_archive_id", "preprocessing_sha256"):
        if info[key] != original_info[key]:
            raise ValueError(f"The requested comparison differs from the original run on {key}")

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "dinov2_finetuned_12ep.pt"
    if checkpoint_path.is_file():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)["info"]
        if saved.get("epoch") != EPOCHS or any(saved.get(key) != value for key, value in info.items()):
            raise ValueError(f"Incompatible checkpoint: {checkpoint_path}")
        print(f"Evaluating the saved epoch-{EPOCHS} checkpoint", flush=True)
    else:
        print(f"Fine-tuning on {device}, with {len(valid):,} validation crops after each epoch", flush=True)
        checkpoint = train_and_record(train, valid, crops, device, workers, info, output_dir)
        saved = checkpoint["info"]
        write_atomic(checkpoint_path, lambda path: torch.save(checkpoint, path), ".pt")
        del checkpoint

    model = load_dinov2_finetuned(checkpoint_path, device)
    pred, conf = predict(model, eval_loader(test, crops, device, workers), device)
    scores = mc.compute_metrics(test.label, pred)
    test_predictions = test[["crop_id", "image_id", "label", "code"]].assign(
        k="all", seed=SEED, pred=pred, conf=conf)
    run = dict(model="dinov2_12_epochs", k="all", seed=SEED, n_train=len(train), **scores)
    check_predictions(test, pd.DataFrame([run]), test_predictions, EXPERIMENT)

    old_epochs = original_info["recipe"]["full_epochs"]
    comparison = pd.DataFrame([
        dict(model="dinov2_5_epochs", epochs=old_epochs, **original[METRICS].to_dict()),
        dict(model="dinov2_12_epochs", epochs=EPOCHS, **scores),
        dict(model="resnet50_vicky_12_epochs", epochs=EPOCHS, **vicky[METRICS].to_dict()),
    ]).assign(seed=SEED, batch_size=TRAIN_BATCH_SIZE, n_train=len(train), n_test=len(test))
    for metric in METRICS:
        comparison[f"{metric}_delta_vs_dinov2_5ep_pp"] = 100 * (comparison[metric] - original[metric])
        comparison[f"{metric}_delta_vs_vicky_pp"] = 100 * (comparison[metric] - vicky[metric])

    for name, frame in (
        ("validation_history", pd.DataFrame(saved["validation"])),
        ("test_predictions", test_predictions),
        ("comparison", comparison),
    ):
        write_atomic(output_dir / f"{name}.csv", lambda path: frame.to_csv(path, index=False), ".csv")
    write_atomic(output_dir / "run_info.json",
                 lambda path: path.write_text(json.dumps(dict(saved, test=scores), indent=2) + "\n"),
                 ".json")
    print(comparison.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-dir", type=Path, default=SHARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "full_budget_12_epochs")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_full_12_epochs(args.shared_dir, args.output_dir, args.device, args.workers)
