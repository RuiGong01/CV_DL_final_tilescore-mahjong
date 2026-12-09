"""Onboarding step 1: cut tiles out of a customer's photos and pre-sort them by the current model's guess.

    uv run python scripts/make_crops.py --photos path/to/new_set_photos --out onboarding/new_set_crops

Writes one sub-folder per tile code (1m ... 7z) with one JPEG per detected tile, named
<photo>__<index>__<confidence>.jpg. The operator then only *moves the wrong files* to the right folder (any file
manager works) and deletes non-tiles. That folder is the input of onboard_tile_set.py. Inference only, no training.
"""
import argparse
import sys
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent.parent))   # tilescore/ on the path -> `core` package
import core.pipeline as mp  # noqa: E402
from core.pipeline import mc  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", required=True, type=_P, help="folder with photos of the new tile set")
    ap.add_argument("--out", required=True, type=_P, help="output folder for the pre-sorted crops")
    ap.add_argument("--detector", default="rfdetr_small", choices=list(mp.DETECTORS))
    ap.add_argument("--classifier", default="dinov2", choices=list(mp.CLASSIFIERS))
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    photos = sorted(p for p in a.photos.rglob("*") if p.suffix.lower() in IMG_EXT)
    if not photos:
        sys.exit(f"no images found in {a.photos}")
    for code in mc.TENHOU_CODES:
        (a.out / code).mkdir(parents=True, exist_ok=True)
    pipe = mp.Pipeline()
    total = 0
    for p in photos:
        img = mc.load_image(p)
        res = pipe.run(img, a.detector, a.classifier, conf=a.conf)
        for i, t in enumerate(res.tiles):
            mc.crop_tile(img, t.box).save(a.out / t.code / f"{p.stem}__{i:03d}__{t.prob:.2f}.jpg", quality=95)
        total += len(res.tiles)
        print(f"{p.name}: {len(res.tiles)} tiles")
    print(f"\n{total} crops written to {a.out}/<tile code>/. Next: move misfiled crops to the right folder "
          f"(low numbers at the end of a file name = low confidence, check those first), then run onboard_tile_set.py.")


if __name__ == "__main__":
    main()
