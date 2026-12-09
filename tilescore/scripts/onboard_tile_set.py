"""Onboarding step 2: adapt the tile classifier to a new tile set from a few labelled crops per tile.

    uv run python scripts/onboard_tile_set.py --crops onboarding/new_set_crops --name clubA \
        [--classifier dinov2] [--shots 5] [--eval onboarding/new_set_heldout]

--crops   folder with one sub-folder per tile code (1m ... 9m, 1p ... 9p, 1s ... 9s, 1z ... 7z; the team's
          "00_1m" style names also work), e.g. the output of make_crops.py after the operator fixed it.
          At most --shots crops per tile are used (default 5 -> 170 crops for all 34 tiles).
--eval    optional held-out crops of the new set (same layout) to measure accuracy before/after.

What it does (one training run, ~1.5-2 min on an RTX 4070 laptop GPU, ~2 GB GPU memory):
  1. starts from the deployed full-data checkpoint in models/
  2. mixes in the same number of original-set crops ("replay", Task 2's 5-shot split) so the model does not
     forget the original tiles; skipped with a warning if data/crops is missing
  3. fine-tunes with Task 2's few-shot recipe (400 AdamW steps, batch 32, label smoothing 0.1)
  4. reports accuracy before/after on --eval and on the original test crops (if available)
  5. saves models/<classifier>_<name>.pt in the original checkpoint format

Use the new model in the app or any script with an environment variable, e.g.
    TILESCORE_DINOV2=models/dinov2_clubA.pt uv run streamlit run app.py
Promotion gates and rollback are in docs/ONBOARDING_NEW_TILE_SET.md.
"""
import argparse
import random
import sys
import time
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))   # tilescore/ on the path -> `core` package
sys.path.insert(0, str(_P(__file__).resolve().parent))
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import core.pipeline as mp  # noqa: E402
from core.pipeline import mc  # noqa: E402
import adapt_fewshot as af  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def read_folder(root: _P, shots=None, seed=0):
    """{tile index: [PIL crops]} from a folder with one sub-folder per tile code."""
    rng = random.Random(seed)
    crops, labels, counts = [], [], {}
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        code = sub.name.split("_")[-1]
        if code not in mc.CODE_TO_IDX:
            print(f"  skipping folder {sub.name} (not a tile code)")
            continue
        files = sorted(p for p in sub.iterdir() if p.suffix.lower() in IMG_EXT)
        if shots:
            files = rng.sample(files, min(shots, len(files)))
        counts[code] = len(files)
        for f in files:
            crops.append(Image.open(f).convert("RGB")); labels.append(mc.CODE_TO_IDX[code])
    return crops, labels, counts


def accuracy(model, name, crops, labels):
    return af.acc_crops(model, name, crops, labels) if crops else float("nan")


def save(model, name, path, meta):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if name == "resnet50":
        mc.save_classifier(path, model, extra={"onboarding": meta})
    else:
        orig = torch.load(mp.WEIGHTS["dinov2"], map_location="cpu", weights_only=True)
        info = dict(orig["info"]); info["onboarding"] = meta
        torch.save({"info": info, "state_dict": sd}, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", required=True, type=_P)
    ap.add_argument("--name", required=True, help="short name of the tile set / customer, used in the file name")
    ap.add_argument("--classifier", default="dinov2", choices=["dinov2", "resnet50"])
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--eval", type=_P, default=None)
    ap.add_argument("--steps", type=int, default=af.STEPS, help="optimizer steps (default: Task 2 recipe, 400)")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    af.STEPS = a.steps
    name = a.classifier

    crops, labels, counts = read_folder(a.crops, a.shots, a.seed)
    missing = [c for c in mc.TENHOU_CODES if counts.get(c, 0) == 0]
    few = [c for c in mc.TENHOU_CODES if 0 < counts.get(c, 0) < a.shots]
    print(f"new-set crops: {len(labels)} over {sum(1 for v in counts.values() if v)} of 34 tile types")
    if missing:
        print(f"  WARNING: no crops for {', '.join(missing)} (those tiles are not adapted; without replay they may get worse)")
    if few:
        print(f"  note: fewer than {a.shots} crops for {', '.join(few)}")
    ev_crops, ev_labels, _ = read_folder(a.eval) if a.eval else ([], [], {})

    replay, mj_test = ([], []), ([], [])
    if (mp.ROOT / "data" / "crops").exists() and not a.no_replay:
        meta = pd.read_csv(mp.ROOT / "resources" / "crops_metadata.csv")
        splits = pd.read_csv(mp.ROOT / "resources" / "kshot_splits.csv")
        rep = meta[meta.crop_id.isin(mc.kshot_ids(splits, a.shots, a.seed % 3))]
        tst = meta[meta.split == "test"]
        load = lambda df: ([Image.open(mp.ROOT / "data" / "crops" / p).convert("RGB") for p in df.rel_path], df.label.tolist())
        try:
            replay, mj_test = load(rep), load(tst)
            print(f"replay: {len(replay[1])} original-set crops; forgetting check on {len(mj_test[1])} original test crops")
        except FileNotFoundError:
            print("  WARNING: data/crops incomplete; training without replay (see SETUP.md to extract crops.zip)")
            replay, mj_test = ([], []), ([], [])
    elif not a.no_replay:
        print("  WARNING: data/crops not found; training without replay (see SETUP.md to extract crops.zip)")

    base = af.fresh(name)
    before_new, before_old = accuracy(base, name, ev_crops, ev_labels), accuracy(base, name, *mj_test)
    del base; torch.cuda.empty_cache()
    t0 = time.perf_counter()
    model = af.finetune(af.fresh(name), name, crops + replay[0], labels + replay[1], a.seed)
    secs = time.perf_counter() - t0
    after_new, after_old = accuracy(model, name, ev_crops, ev_labels), accuracy(model, name, *mj_test)

    out = mp.MODELS / f"{name}_{a.name}.pt"
    meta = {"tile_set": a.name, "shots": a.shots, "n_new": len(labels), "n_replay": len(replay[1]),
            "steps": a.steps, "seed": a.seed, "train_seconds": round(secs, 1), "base": mp.WEIGHTS[name].name,
            "eval_new_before": before_new, "eval_new_after": after_new,
            "original_test_before": before_old, "original_test_after": after_old}
    save(model, name, out, meta)
    fmt = lambda v: "n/a" if v != v else f"{v:.1%}"
    print(f"\ntrained in {secs:.0f} s -> {out}")
    print(f"new tile set (held-out):   {fmt(before_new)} -> {fmt(after_new)}")
    print(f"original tile set (test):  {fmt(before_old)} -> {fmt(after_old)}")
    print(f"\nTry it:  TILESCORE_{name.upper()}={out.relative_to(mp.ROOT)} uv run streamlit run app.py")


if __name__ == "__main__":
    main()
