# Test data used by the evaluation scripts

Everything here is public. The data is **not stored in this GitHub repository** (about 400 MB). Re-download it as described
in `SETUP.md` section 5 and place it in the folders below.

| Folder | Source | License | What is included |
|---|---|---|---|
| `mahjong-vtacs-mexax-m4vyu-sjtd-2/test/` | Roboflow RF100-VL `rf-100-vl/mahjong-vtacs-mexax-m4vyu-sjtd` v2 (from MJOD-2136) | MIT | the 214 test photos + COCO annotations (train/valid left out) |
| `crops/` | Task 2 crops (`task2_C_resnet/crops.zip`), subset | as above | the 1,694 test crops + the k-shot training crops used by the adaptation scripts |
| `external/rf_riichi/` | Roboflow `riichimahjongdetection/riichi-mahjong-detection` v3 | CC BY 4.0 | valid + test splits |
| `external/rf_chinese/` | Roboflow `riichimahjongdetection/chinese-mahjong-detection` v4 | CC BY 4.0 | valid + test splits |
| `external/camerash/` | github.com/Camerash/mahjong-dataset | MIT | `data.csv` + images |
| `external/mahjong_soul/` | huggingface.co/datasets/pjura/mahjong_souls_tiles | Apache-2.0 | test split |

None of the external sets was used to train any model.
