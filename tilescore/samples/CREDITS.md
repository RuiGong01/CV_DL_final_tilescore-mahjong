# Sample photo sources

- `sample_*.jpg`: downscaled test-split photos from the training dataset: RF100-VL "mahjong"
  (Roboflow `rf100-vl/mahjong-vtacs-mexax-m4vyu-sjtd` v2), which comes from MJOD-2136 (github.com/jaheel/MJOD-2136).
- `ext_riichi_*.jpg`: "Riichi Mahjong Detection" by riichimahjongdetection, Roboflow Universe,
  https://universe.roboflow.com/riichimahjongdetection/riichi-mahjong-detection, licensed CC BY 4.0. Unmodified.
- `ext_chinese_*.jpg`: "Chinese Mahjong Detection" by riichimahjongdetection, Roboflow Universe,
  https://universe.roboflow.com/riichimahjongdetection/chinese-mahjong-detection, licensed CC BY 4.0. Unmodified.
- `ext_win_chinese_*.jpg`: winning hands from the same "Chinese Mahjong Detection" dataset (CC BY 4.0, unmodified;
  original files `hand_014` and `hand_017`). `014` also shows flower tiles, which are outside our 34 classes.

The `ext_*` photos were never used to train any of our models (out-of-distribution demo images).
