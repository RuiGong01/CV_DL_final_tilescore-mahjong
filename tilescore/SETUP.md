# Setup: run TileScore on your own machine

Tested on Windows 11 + WSL2 (Ubuntu) with an RTX 4070 Laptop GPU. The same steps work on Linux, on Windows
(PowerShell), and on macOS (CPU / Apple Silicon, slower).

## 1. Get the folder

Download the `tilescore` folder from the shared Google Drive (inside `TileScore_Task3_for_Drive/`; Drive
gives you a zip, so unzip it) and put it anywhere on a local disk. Don't run it from a live-synced Google Drive or
OneDrive folder, because `uv` writes a large `.venv/` next to the code.

You should see `app.py`, `pyproject.toml`, `uv.lock`, `models/` (4 model files, ≈ 300 MB) and `samples/`.

## 2. Install uv (once)

uv is a fast Python package manager. It also installs the right Python (3.12) for you.

```bash
# macOS / Linux / WSL
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
# Windows PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal afterwards so `uv` is on your PATH.

## 3. Install the dependencies (once, ≈ 5 GB download on NVIDIA machines)

```bash
cd path/to/tilescore
uv sync
```

This reads `pyproject.toml` + `uv.lock` and installs exactly the versions we used: Python 3.12, PyTorch 2.11,
Ultralytics (YOLO), RF-DETR, Streamlit, and the `mahjong` scoring library.

- **Linux / Windows**: installs the CUDA 12.8 build of PyTorch. You need an NVIDIA driver ≥ 570. Without an NVIDIA GPU it still
  runs on the CPU.
- **macOS**: installs the standard PyPI build (CPU). Expect 1–3 s per photo.

**Chinese Official scoring (optional).** The app scores Japanese riichi out of the box. For Chinese Official
(Guobiao) rules, also install the `PyMahjongGB` library. It compiles from C++ source, so it needs a C++ compiler
(already present on most Linux/WSL setups; on Windows install "Desktop development with C++" from Visual Studio
Build Tools; on macOS run `xcode-select --install`):

```bash
uv sync --extra chinese
```

Without it the app still runs; the Chinese rules button is simply hidden. Note that a plain `uv sync` removes
extras again, so keep using `uv sync --extra chinese` once you have opted in.

Check the GPU (optional):

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 4. Run the app

```bash
uv run streamlit run app.py
```

Open http://localhost:8501. The first page load after starting the server loads all four models into the GPU
(about 10–30 s, roughly 1–2 GB of GPU memory); after that, switching models and comparing them is instant. Before a
demo, open the page once so this has already happened. The first run needs **internet once**: the DINOv2 classifier fetches Meta's
model code through Torch Hub (cached in `~/.cache/torch/hub` afterwards). Model loading takes 10–30 s the first
time. Each photo then takes about 0.1–0.2 s on a GPU or 1–3 s on a CPU.

Things to try:
1. **Score a hand** (settings are in the panel on the left of the tab). The default sample is a ready hand from the
   test set; the score card lists each winning tile and what it would be worth. **🎲 Random sample** jumps to another
   sample: three more ready hands (training photos) and eight photos of 1 to 54 tiles.
2. Switch **Scoring rules** between Japanese riichi and Chinese Official, self-draw or discard, and the winds.
3. **Compare models** (its own control bar): two detectors (Task 1), two classifiers on the same boxes (Task 2), or
   all six pipelines. **🎲 Random test photo** draws one of the 214 labelled test photos and marks every tile
   right/wrong against the answer key; **⬆️ Upload** compares the models on your own photo instead (agree/disagree, no answer key).
4. Detection thresholds (confidence, duplicate merging, the "check by eye" level) are in the sidebar (›) and
   apply to both tabs.
5. Use **Upload** or **Camera** with your own photos. The webcam only works on `localhost` or over HTTPS.

Other devices on the same Wi-Fi can open the "Network URL" Streamlit prints. They can upload photos but not use the camera over plain HTTP.

## 5. Reproduce the evaluation (optional)

None of this is needed for the app, and every result is already in `results/` and `figures/`.

**If you got the folder from the team Drive, the data is already in `data/`.** It holds the MJOD test split,
the external test sets, and the tile crops the adaptation scripts need. Skip the downloads below and just run:

```bash
uv run python scripts/evaluate_end_to_end.py     # ~2 min on GPU → results/*.csv
uv run python scripts/evaluate_external.py       # ~5 min on GPU → results/external/*.csv
uv run python scripts/make_figures.py            # → figures/*.png
```

Only if `data/` is missing (for example from a code-only copy), download it yourself as below. Use **your own** free
Roboflow API key (roboflow.com → Settings → API Keys). Never commit or share a key.

**In-distribution test set (214 photos):**

```bash
ROBOFLOW_API_KEY=your_key uv run python scripts/download_dataset.py     # → data/mahjong-vtacs-mexax-m4vyu-sjtd-2/
uv run python scripts/evaluate_end_to_end.py                           # → results/*.csv  (~2 min on GPU)
uv run python scripts/make_figures.py                                  # → figures/*.png
```

On Windows PowerShell, set the key first with `$env:ROBOFLOW_API_KEY="your_key"`, then run the command without the prefix.

**External (out-of-distribution) sets:** put them under `data/external/` as shown below, then run
`uv run python scripts/evaluate_external.py` (≈ 5 min on GPU).

| Folder | How to get it |
|---|---|
| `data/external/rf_riichi/` | Roboflow Universe, workspace `riichimahjongdetection`, project `riichi-mahjong-detection`, **version 3**, export format *COCO* (needs `valid/` and `test/`) |
| `data/external/rf_chinese/` | same workspace, project `chinese-mahjong-detection`, **version 4**, *COCO* |
| `data/external/camerash/` | `train.zip` from github.com/Camerash/mahjong-dataset, unzipped so that `data.csv` and `images/` sit directly in this folder |
| `data/external/mahjong_soul/` | `uv run hf download pjura/mahjong_souls_tiles --repo-type dataset --local-dir data/external/mahjong_soul` (needs `dataset/test/`) |

A Roboflow export from Python:

```bash
ROBOFLOW_API_KEY=your_key uv run python -c "
import os; from roboflow import Roboflow
ws = Roboflow(api_key=os.environ['ROBOFLOW_API_KEY']).workspace('riichimahjongdetection')
ws.project('riichi-mahjong-detection').version(3).download('coco', location='data/external/rf_riichi')
ws.project('chinese-mahjong-detection').version(4).download('coco', location='data/external/rf_chinese')"
```

**Tile crops (only for the adaptation scripts):** Task 2's `crops.zip` (≈ 940 MB, in the repo's
`task2_C_resnet/` folder). The zip already contains a top-level `crops/` folder, so extract it into `data/`
to get `data/crops/train/00_1m/...` and `data/crops/test/...`:

```bash
unzip path/to/crops.zip -d data/
```

## 6. Heavy jobs: read before running

`scripts/adapt_fewshot.py` runs the full adaptation experiment (≈ 24 fine-tuning runs). It keeps the GPU at
100 % for a long time and froze a laptop during our tests. Run it only on a desktop or a cloud GPU. A single
onboarding run (`scripts/onboard_tile_set.py`) takes about 2 minutes and about 2 GB of GPU memory. See
[docs/ONBOARDING_NEW_TILE_SET.md](docs/ONBOARDING_NEW_TILE_SET.md).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is `False` on an NVIDIA machine | Update the NVIDIA driver (≥ 570 for CUDA 12.8). On WSL, install the Windows driver, not a Linux one. |
| DINOv2 load fails with a network error | The first run needs internet for Torch Hub. Run it once online, and later runs work offline. |
| `CUDA out of memory` | Close other GPU apps, or pick YOLO26n + ResNet-50 in the sidebar (smallest pair). |
| Port 8501 in use | `uv run streamlit run app.py --server.port 8502` |
| `uv sync` resolves different versions | Use `uv sync --frozen` to install exactly what is in `uv.lock`. |
| Camera button greyed out on a phone | Browsers allow the camera only on `localhost`/HTTPS. Upload a photo instead. |

## What is deliberately not shipped

- `.venv/` (≈ 5 GB, machine-specific): `uv sync` rebuilds it from `uv.lock` in a few minutes.
- The MJOD train/valid photos (1.7 GB): only needed to retrain the detectors (Task 1 notebooks).
- `results/logs/`: run logs, regenerated by the scripts.
