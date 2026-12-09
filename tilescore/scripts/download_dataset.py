"""Download the RF100-VL mahjong dataset (v2, COCO format) used by Task 1 and Task 2.

Usage:  ROBOFLOW_API_KEY=... uv run python scripts/download_dataset.py
Images land in data/mahjong-vtacs-mexax-m4vyu-sjtd-2/{train,valid,test}/ (ignored by the report; not submitted).
"""
import os
import sys
from pathlib import Path

from roboflow import Roboflow

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def main():
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("Set ROBOFLOW_API_KEY (any Roboflow account key works; the dataset is public).")
    DATA.mkdir(exist_ok=True)
    os.chdir(DATA)
    project = Roboflow(api_key=key).workspace("rf100-vl").project("mahjong-vtacs-mexax-m4vyu-sjtd")
    ds = project.version(2).download("coco", location=str(DATA / "mahjong-vtacs-mexax-m4vyu-sjtd-2"))
    for split in ("train", "valid", "test"):
        print(split, len(list((Path(ds.location) / split).glob("*.jpg"))), "images")


if __name__ == "__main__":
    main()
