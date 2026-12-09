"""Fine-tune every ViT-S/14 block and a new tile head on the fixed Task 2 budgets."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler

from dinov2_classifier import (
    ENCODER, ENCODER_REVISION, SHARED_DIR, WEIGHTS_URL, build_finetuned_network, mc,
    select_device,
)
from run_experiments import (
    BUDGETS, EXPERIMENTS, HERE, MATCHED_FEWSHOT_MODEL, MATCHED_FEWSHOT_STEM, METRICS, PACKAGES,
    check_predictions, crop_archive_id, read_data,
)

MODEL = "dinov2_ft"
MATCHED_MODEL = "dinov2_ft_5shot_matched"
RECIPE = {
    "full_epochs": 5,
    "full_batch_size": 64,
    "few_steps": 140,
    "few_batch_size": 24,
    "backbone_lr": 5e-5,
    "head_lr": 1e-3,
    "weight_decay": 0.05,
    "label_smoothing": 0.1,
}
EVAL_BATCH_SIZE = 32
COLUMNS = ["model", "k", "seed", "n_train", "top1", "macro_f1"]


def make_train_loader(frame, crops, device, seed, k, workers, recipe):
    dataset = mc.CropDataset(frame, crops, mc.build_train_transform())
    generator = torch.Generator().manual_seed(seed)
    options = dict(generator=generator, num_workers=workers, pin_memory=device.type == "cuda",
                   persistent_workers=workers > 0, drop_last=True)
    if k == "all":
        return DataLoader(dataset, batch_size=recipe["full_batch_size"], shuffle=True, **options)
    batch_size = recipe["few_batch_size"]
    sampler = RandomSampler(dataset, replacement=True, num_samples=recipe["few_steps"] * batch_size,
                            generator=generator)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, **options)


def make_optimizer(model, device, recipe):
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lr = recipe["head_lr"] if name.startswith("1.") else recipe["backbone_lr"]
        decay = recipe["weight_decay"] if param.ndim > 1 else 0.0
        groups.setdefault((lr, decay), []).append(param)
    return torch.optim.AdamW(
        [{"params": params, "lr": lr, "weight_decay": decay}
         for (lr, decay), params in groups.items()],
        fused=device.type == "cuda",
    )


@torch.inference_mode()
def predict(model, loader, device, *, rotations=(0,)):
    """Average class probabilities over the given quarter-turns of each crop."""
    model.eval()
    probabilities = []
    for images, _ in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        views = [
            model(torch.rot90(images, turns, dims=(-2, -1)).contiguous() if turns else images)
            .float().softmax(1)
            for turns in rotations
        ]
        averaged = views[0] if len(views) == 1 else torch.stack(views).mean(0)
        probabilities.append(averaged.cpu().numpy())
    probabilities = np.concatenate(probabilities)
    if not np.isfinite(probabilities).all():
        raise ValueError("Fine-tuned model returned non-finite probabilities")
    return probabilities.argmax(1), probabilities.max(1)


def train_one(frame, crops, device, k, seed, workers, recipe, *, layernorm_only=False, on_epoch_end=None):
    mc.seed_everything(seed)
    model = build_finetuned_network(device)
    backbone = model[0]
    end_blocks = (backbone.blocks[0], backbone.blocks[-1])
    if layernorm_only:
        backbone.requires_grad_(False)
        for module in backbone.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.requires_grad_(True)
        probes = [block.norm1.weight for block in end_blocks]
        checked_frozen_weights = [block.attn.qkv.weight for block in end_blocks]
        frozen_before = [p.detach().cpu().clone() for p in checked_frozen_weights]
        probe_key = "layernorm_weight_delta_l2_block_0_and_11"
        scope = "LayerNorm and head"
    else:
        probes = [block.attn.qkv.weight for block in end_blocks]
        probe_key = "backbone_weight_delta_l2_block_0_and_11"
        scope = "full backbone and head"

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not layernorm_only and trainable != sum(p.numel() for p in model.parameters()):
        raise ValueError("Every backbone and head parameter must be trainable")
    before = [p.detach().cpu().clone() for p in probes]
    loader = make_train_loader(frame, crops, device, seed, k, workers, recipe)
    epochs = recipe["full_epochs"] if k == "all" else 1
    total_steps = len(loader) * epochs
    warmup = (int(len(loader) * recipe.get("full_warmup_epochs", 0.5))
              if k == "all" else total_steps // 20)
    warmup = max(1, warmup)
    optimizer = make_optimizer(model, device, recipe)

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        decay = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, decay)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=recipe["label_smoothing"])
    t0 = time.monotonic()
    loss_history = []
    step = 0
    print(f"Starting {k} seed {seed} | {len(frame)} crops | {total_steps} updates | "
          f"{scope} | {trainable:,} trainable parameters",
          flush=True)
    for epoch in range(epochs):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for x, y in loader:
            x = x.to(device, non_blocking=use_amp)
            y = y.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            loss_sum += loss.detach()
            step += 1
            if step % 50 == 0 or step == total_steps:
                current = loss.detach().item()
                if not math.isfinite(current):
                    raise ValueError(f"Non-finite loss in {k} seed {seed} at step {step}")
                print(f"{k} seed {seed} | {step}/{total_steps} | loss {current:.3f} | {time.monotonic()-t0:.0f}s",
                      flush=True)
        loss_history.append({"epoch": epoch + 1, "loss": loss_sum.item() / len(loader)})
        if on_epoch_end is not None:
            on_epoch_end(model, loss_history[-1])
    changes = [float(torch.linalg.vector_norm(p.detach().cpu() - start))
               for p, start in zip(probes, before, strict=True)]
    if any(not math.isfinite(change) or change <= 0 for change in changes):
        raise ValueError("A checked backbone block did not update")
    if layernorm_only and any(
        not torch.equal(p.detach().cpu(), start)
        for p, start in zip(checked_frozen_weights, frozen_before, strict=True)
    ):
        raise ValueError("A frozen attention weight changed during LayerNorm tuning")
    return model, {
        "train_seconds": time.monotonic() - t0,
        "trainable_parameters": int(trainable),
        "optimizer_steps": step, "warmup_steps": warmup, "train_loss": loss_history,
        probe_key: changes,
    }


def write_atomic(path, writer, suffix):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=suffix, delete=False) as handle:
        pending = Path(handle.name)
    try:
        writer(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def finetuning_info(archive_id, splits_path, device, workers, recipe):
    return {
        "encoder": ENCODER, "encoder_revision": ENCODER_REVISION, "weights_url": WEIGHTS_URL,
        "common_version": mc.__version__, "tenhou_codes": mc.TENHOU_CODES,
        "img_size": mc.IMG_SIZE, "pad_ratio": mc.PAD_RATIO,
        "recipe": recipe, "eval_batch_size": EVAL_BATCH_SIZE,
        "crop_archive_id": archive_id, "device": str(device), "workers": workers,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.platform(),
        "python": platform.python_version(), "packages": {package: version(package) for package in PACKAGES},
        "preprocessing_sha256": hashlib.sha256(Path(mc.__file__).read_bytes()).hexdigest(),
        "kshot_splits_sha256": hashlib.sha256(splits_path.read_bytes()).hexdigest(),
        "precision": "CUDA FP16 autocast for training; FP32 evaluation" if device.type == "cuda" else "FP32",
    }


def run_finetuning(shared_dir=SHARED_DIR, output_dir=HERE, extract_dir=None,
                   device=None, workers=2, *, match_vicky_5shot=False, match_vicky_fewshot=False):
    shared_dir, output_dir = Path(shared_dir), Path(output_dir)
    device = select_device(device)
    if match_vicky_5shot and match_vicky_fewshot:
        raise ValueError("Select only one matched-budget experiment")
    matched = match_vicky_5shot or match_vicky_fewshot
    if matched:
        recipe = dict(RECIPE, few_steps=400, few_batch_size=32)
        budgets = {"5"} if match_vicky_5shot else {"1", "5", "10"}
        experiments = [(k, seed) for k, seed in EXPERIMENTS if k in budgets]
        run_order = experiments
        model_name = MATCHED_MODEL if match_vicky_5shot else MATCHED_FEWSHOT_MODEL
        output_stem = "dinov2_finetuned_5shot_matched" if match_vicky_5shot else MATCHED_FEWSHOT_STEM
    else:
        recipe = RECIPE
        experiments = EXPERIMENTS
        run_order = [EXPERIMENTS[-1], *EXPERIMENTS[:-1]]
        model_name = MODEL
        output_stem = "dinov2_finetuned"

    meta, train, test, splits = read_data(shared_dir)
    archive = shared_dir / "crops.zip"
    identity = crop_archive_id(archive, meta)
    extract_dir = Path(extract_dir or (Path(tempfile.gettempdir()) / "mahjong_task2")) / identity[:16]
    crops = mc.ensure_crops(archive, extract_dir)
    run_info = finetuning_info(identity, shared_dir / "kshot_splits.csv", device, workers, recipe)
    if matched:
        original = json.loads((HERE / "models" / "dinov2_finetuned_info.json").read_text())
        shared_keys = ("encoder_revision", "crop_archive_id", "kshot_splits_sha256", "preprocessing_sha256")
        for key in shared_keys:
            if run_info[key] != original[key]:
                raise ValueError(f"The matched run and original DINOv2 run differ on {key}")
        if original["recipe"] != RECIPE:
            raise ValueError("The original DINOv2 recipe differs from the stored experiment defaults")
        paired_baselines = load_fewshot_baselines(shared_dir, experiments)

    fingerprint = hashlib.sha256(json.dumps(run_info, sort_keys=True).encode()).hexdigest()[:16]
    cache = output_dir / "cache" / f"finetuning_{fingerprint}"
    results = output_dir / "results"
    models = output_dir / "models"
    for path in (cache, results, models):
        path.mkdir(parents=True, exist_ok=True)
    print(f"Fine-tuning on {device} | {run_info['precision']} | {workers} loader workers", flush=True)
    model_path = models / "dinov2_finetuned_full.pt"

    test_loader = DataLoader(mc.CropDataset(test, crops, mc.build_eval_transform()),
                             batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=workers,
                             persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    rows, pred_tables, details = {}, {}, {}
    for k, seed in run_order:
        key = f"{k}_{seed}"
        record_path = cache / f"{key}.npz"
        frame = train if k == "all" else train[train["crop_id"].isin(mc.kshot_ids(splits, int(k), seed))]
        if record_path.exists() and (k != "all" or model_path.is_file()):
            with np.load(record_path, allow_pickle=False) as record:
                pred, conf = record["pred"], record["conf"]
                detail = json.loads(record["details"].item())
            print(f"Loaded completed {k} seed {seed}", flush=True)
        else:
            model, detail = train_one(frame, crops, device, k, seed, workers, recipe)
            pred, conf = predict(model, test_loader, device)
            if k == "all":
                checkpoint = {
                    "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                    "info": dict(run_info, **detail, n_train=len(frame), n_test=len(test),
                                 **mc.compute_metrics(test.label, pred)),
                }
                write_atomic(model_path, lambda path: torch.save(checkpoint, path), ".pt")
                del checkpoint
            del model
            write_atomic(record_path,
                         lambda path: np.savez(path, pred=pred, conf=conf, details=json.dumps(detail)), ".npz")
        scores = mc.compute_metrics(test.label, pred)
        rows[k, seed] = dict(model=model_name, k=k, seed=seed, n_train=len(frame), **scores)
        pred_tables[k, seed] = test[["crop_id", "image_id", "label"]].assign(
            k=k, seed=seed, pred=pred, conf=conf)
        details[key] = dict(detail, **scores)
        print(f"Finished {k} seed {seed} | Top-1 {scores['top1']:.4f} | Macro-F1 {scores['macro_f1']:.4f}",
              flush=True)

    runs = pd.DataFrame([rows[key] for key in experiments], columns=COLUMNS)
    preds = pd.concat([pred_tables[key] for key in experiments], ignore_index=True)
    check_predictions(test, runs, preds, experiments)
    runs.to_csv(results / f"{output_stem}_runs.csv", index=False)
    preds.to_csv(results / f"{output_stem}_test_predictions.csv", index=False)
    (models / f"{output_stem}_info.json").write_text(json.dumps(dict(run_info, runs=details), indent=2) + "\n")
    if matched:
        write_fewshot_comparison(runs, paired_baselines, results, match_vicky_5shot)
    return runs, crops


def load_fewshot_baselines(shared_dir, experiments):
    paths = {
        "dinov2_original": (HERE / "results" / "dinov2_finetuned_runs.csv", MODEL),
        "resnet50_vicky": (shared_dir / "results" / "task2_resnet_results.csv", "resnet50_ft"),
    }
    keys = pd.MultiIndex.from_tuples(experiments, names=["k", "seed"])
    baselines = {}
    for label, (path, model) in paths.items():
        runs = pd.read_csv(path, dtype={"k": str})
        selected = runs[runs["model"].eq(model)].set_index(["k", "seed"])
        if not selected.index.is_unique or not keys.isin(selected.index).all():
            raise ValueError(f"Missing or duplicate paired runs for {label}")
        selected = selected.loc[keys]
        if selected["n_train"].tolist() != [BUDGETS[k] for k, _ in experiments]:
            raise ValueError(f"Mismatched training crop counts for {label}")
        baselines[label] = selected[METRICS]
    return baselines


def write_fewshot_comparison(runs, baselines, results_dir, only_five=False):
    variants = {
        "dinov2_original": baselines["dinov2_original"],
        "dinov2_matched": runs.set_index(["k", "seed"])[METRICS],
        "resnet50_vicky": baselines["resnet50_vicky"],
    }
    paired = pd.DataFrame(index=variants["dinov2_matched"].index)
    for metric in METRICS:
        for name, scores in variants.items():
            paired[f"{metric}_{name}"] = 100 * scores[metric]
        matched = paired[f"{metric}_dinov2_matched"]
        paired[f"{metric}_gain_pp"] = matched - paired[f"{metric}_dinov2_original"]
        paired[f"{metric}_gap_to_vicky_pp"] = paired[f"{metric}_resnet50_vicky"] - matched
    if only_five:
        paired.droplevel("k").to_csv(
            results_dir / "dinov2_5shot_budget_comparison.csv", float_format="%.9f")
    else:
        paired.to_csv(results_dir / "dinov2_fewshot_budget_comparison.csv", float_format="%.9f")
    print("Paired means by budget (percent or percentage points):", flush=True)
    print(paired.groupby(level="k", sort=False).mean().round(4).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-dir", type=Path, default=SHARED_DIR)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--extract-dir", type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--workers", type=int, default=2)
    matched_group = parser.add_mutually_exclusive_group()
    matched_group.add_argument("--match-vicky-5shot", action="store_true",
                        help="Train the original three 5-shot splits for 400 updates at batch size 32")
    matched_group.add_argument("--match-vicky-fewshot", action="store_true",
                               help="Use 400 updates and batch size 32 for all nine original few-shot splits")
    args = parser.parse_args()
    run_finetuning(args.shared_dir, args.output_dir, args.extract_dir, args.device, args.workers,
                   match_vicky_5shot=args.match_vicky_5shot,
                   match_vicky_fewshot=args.match_vicky_fewshot)
