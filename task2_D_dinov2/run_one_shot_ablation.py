"""Compare LayerNorm tuning and rotation averaging on the three fixed 1-shot splits."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dinov2_classifier import SHARED_DIR, load_dinov2_finetuned, mc, select_device
from finetune_dinov2 import EVAL_BATCH_SIZE, RECIPE, finetuning_info, predict, train_one, write_atomic
from run_experiments import (
    BUDGETS, HERE, MATCHED_FEWSHOT_STEM, METRICS, check_predictions, crop_archive_id, read_data,
)

EXPERIMENTS = [("1", seed) for seed in range(3)]
FOCUS_CODES = ("4p", "4z", "6s", "8m", "9s", "4m")
ROTATIONS = (0, 1, 2, 3)
FULL = "dinov2_full_single"
LAYERNORM = "dinov2_layernorm_single"
ROTATED = "dinov2_full_rot4"
VICKY = "resnet50_vicky_single"


def read_reference_results(shared_dir, test):
    previous = pd.read_csv(HERE / "results" / f"{MATCHED_FEWSHOT_STEM}_test_predictions.csv",
                           dtype={"k": str})
    previous = previous[previous.k.eq("1")]
    previous_runs = pd.read_csv(HERE / "results" / f"{MATCHED_FEWSHOT_STEM}_runs.csv",
                                dtype={"k": str})
    check_predictions(test, previous_runs[previous_runs.k.eq("1")], previous, EXPERIMENTS)
    baseline_dir = shared_dir / "results"
    vicky_runs = pd.read_csv(baseline_dir / "task2_resnet_results.csv", dtype={"k": str})
    vicky_runs = vicky_runs[vicky_runs.model.eq("resnet50_ft") & vicky_runs.k.eq("1")]
    vicky = pd.concat([
        pd.read_csv(baseline_dir / f"preds_test_resnet50_ft_k1_s{seed}.csv").assign(k=k, seed=seed)
        for k, seed in EXPERIMENTS
    ], ignore_index=True)
    check_predictions(test, vicky_runs, vicky, EXPERIMENTS)
    return previous, vicky


def get_checkpoint(path, frame, crops, device, k, seed, workers, info, *, layernorm_only):
    expected = dict(info, seed=seed, k=k, layernorm_only=layernorm_only,
                    train_crop_ids=frame.crop_id.tolist())
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["info"]
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Incompatible 1-shot checkpoint {path}")
        print(f"Loading completed checkpoint {path.name}", flush=True)
        return load_dinov2_finetuned(path, device), saved["training"]
    model, detail = train_one(frame, crops, device, k, seed, workers, info["recipe"],
                              layernorm_only=layernorm_only)
    checkpoint = {
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "info": dict(expected, training=detail),
    }
    write_atomic(path, lambda target: torch.save(checkpoint, target), ".pt")
    return model, detail


def write_results(output_dir, predictions, runs):
    summary = runs.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    for metric in METRICS:
        means = summary[f"{metric}_mean"]
        summary[f"{metric}_delta_vs_full_pp"] = 100 * (means - means[FULL])
        summary[f"{metric}_delta_vs_vicky_pp"] = 100 * (means - means[VICKY])

    focus = predictions[predictions.code.isin(FOCUS_CODES)].copy()
    focus["correct"] = focus.label.eq(focus.pred)
    summary_recall = focus.groupby(["model", "code"], sort=False).correct.agg(
        n_test="size", n_correct="sum").reset_index().assign(seed="mean")
    seed_recall = focus.groupby(["model", "code", "seed"], sort=False).correct.agg(
        n_test="size", n_correct="sum").reset_index()
    recall = pd.concat([summary_recall, seed_recall], ignore_index=True)
    recall["recall"] = recall.n_correct / recall.n_test
    for model, suffix in ((FULL, "full"), (VICKY, "vicky")):
        reference = recall[recall.model.eq(model)].set_index(["code", "seed"]).recall
        aligned = reference.reindex(pd.MultiIndex.from_frame(recall[["code", "seed"]]))
        recall[f"recall_delta_vs_{suffix}_pp"] = 100 * (recall.recall - aligned.to_numpy())

    for name, frame in (
        ("test_predictions", predictions), ("runs", runs), ("summary", summary.reset_index()),
        ("per_class_recall", recall),
    ):
        write_atomic(output_dir / f"{name}.csv",
                     lambda target: frame.to_csv(target, index=False, float_format="%.12g"), ".csv")
    print(summary.round(6).to_string(), flush=True)


def run_one_shot_ablation(shared_dir, output_dir, device, workers):
    device = select_device(device)
    meta, train, test, splits = read_data(shared_dir)
    previous, vicky = read_reference_results(shared_dir, test)
    archive = shared_dir / "crops.zip"
    identity = crop_archive_id(archive, meta)
    crops = mc.ensure_crops(archive, Path(tempfile.gettempdir()) / "mahjong_task2" / identity[:16])
    recipe = dict(RECIPE, few_steps=400, few_batch_size=32)
    info = finetuning_info(identity, shared_dir / "kshot_splits.csv", device, workers, recipe)
    previous_info = json.loads((HERE / "models" / f"{MATCHED_FEWSHOT_STEM}_info.json").read_text())
    for key in ("recipe", "encoder_revision", "crop_archive_id", "preprocessing_sha256", "kshot_splits_sha256"):
        if info[key] != previous_info[key]:
            raise ValueError(f"The replay differs from the recorded matched run on {key}")
    fingerprint = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:16]
    checkpoint_dir = output_dir / "checkpoints" / fingerprint
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    test_loader = DataLoader(mc.CropDataset(test, crops, mc.build_eval_transform()),
                             batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=workers,
                             persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    test_index = test.set_index("crop_id").index
    truth = test.label.to_numpy()
    tables, rows, verification = [], [], {}
    for k, seed in EXPERIMENTS:
        frame = train[train.crop_id.isin(mc.kshot_ids(splits, int(k), seed))]
        full_path = checkpoint_dir / f"full_seed{seed}.pt"
        model, full_detail = get_checkpoint(full_path, frame, crops, device, k, seed, workers, info,
                                            layernorm_only=False)
        full_pred, full_conf = predict(model, test_loader, device)
        rotated_pred, rotated_conf = predict(model, test_loader, device, rotations=ROTATIONS)
        del model
        original = previous[previous.seed.eq(seed)].set_index("crop_id").reindex(test_index).pred.to_numpy()
        replay_matches = int(np.count_nonzero(full_pred == original))
        full_correct, rotated_correct = full_pred == truth, rotated_pred == truth
        corrected = int(np.count_nonzero(rotated_correct & ~full_correct))
        corrupted = int(np.count_nonzero(full_correct & ~rotated_correct))
        print(f"Seed {seed} replay: {replay_matches}/{len(test)} previous predictions reproduced | "
              f"rotation corrected {corrected} and changed {corrupted} correct predictions to wrong", flush=True)

        norm_path = checkpoint_dir / f"layernorm_seed{seed}.pt"
        model, norm_detail = get_checkpoint(norm_path, frame, crops, device, k, seed, workers, info,
                                            layernorm_only=True)
        norm_pred, norm_conf = predict(model, test_loader, device)
        del model
        baseline = vicky[vicky.seed.eq(seed)].set_index("crop_id").reindex(test_index)
        variants = {
            FULL: (full_pred, full_conf),
            LAYERNORM: (norm_pred, norm_conf),
            ROTATED: (rotated_pred, rotated_conf),
            VICKY: (baseline.pred.to_numpy(), baseline.conf.to_numpy()),
        }
        for name, (pred, conf) in variants.items():
            scores = mc.compute_metrics(truth, pred)
            rows.append(dict(model=name, k=k, seed=seed, n_train=len(frame), n_test=len(test), **scores))
            tables.append(test[["crop_id", "image_id", "label", "code"]].assign(
                model=name, k=k, seed=seed, pred=pred, conf=conf))
            print(f"Seed {seed} {name} | Top-1 {scores['top1']:.4%} | Macro-F1 {scores['macro_f1']:.4%}", flush=True)
        verification[str(seed)] = {
            "full_checkpoint": str(full_path.relative_to(output_dir)),
            "layernorm_checkpoint": str(norm_path.relative_to(output_dir)),
            "full_training": full_detail, "layernorm_training": norm_detail,
            "replay_matches": replay_matches, "n_test": len(test),
            "rotation_corrected": corrected, "rotation_corrupted": corrupted,
        }

    predictions, runs = pd.concat(tables, ignore_index=True), pd.DataFrame(rows)
    for name in (FULL, LAYERNORM, ROTATED, VICKY):
        check_predictions(test, runs[runs.model.eq(name)], predictions[predictions.model.eq(name)], EXPERIMENTS)
    if not runs.n_train.eq(BUDGETS["1"]).all():
        raise ValueError("Every 1-shot run must use exactly 34 labeled crops")
    write_results(output_dir, predictions, runs)
    manifest = dict(info, rotation_degrees=[90 * turn for turn in ROTATIONS], seeds=verification)
    write_atomic(output_dir / "verification.json",
                 lambda target: target.write_text(json.dumps(manifest, indent=2) + "\n"), ".json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-dir", type=Path, default=SHARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results" / "one_shot_ablation")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_one_shot_ablation(args.shared_dir, args.output_dir, args.device, args.workers)
