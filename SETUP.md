# Setup Guide

This project runs **three** components that each need their own weights:

| Component | Purpose | Required files |
|---|---|---|
| **AdaIN** (existing) | Original style-transfer pipeline | `decoder.pth`, `vgg_normalised.pth` |
| **MicroAST** (new) | Lightweight, real-time style transfer | 4 small `.pth.tar` checkpoints |
| **SAM-2** (Tab 3) | Click-based region segmentation | `sam2.1_hiera_small.pt` + the `sam2` Python package |

Follow the three sections below in order. Commands assume you are in the project root.

---

## 0. Python environment

You are on Python 3.10, macOS, M3 Pro (Apple Silicon). The code auto-picks the best device in this order: CUDA → MPS (Apple Silicon GPU) → CPU. On your Mac it will use **MPS**.

```bash
# If you don't already have a venv:
python3.10 -m venv .venv
source .venv/bin/activate

# Core dependencies:
pip install torch torchvision gradio pillow numpy
```

For SAM-2 you'll also need `hydra-core` and `iopath`; they're installed automatically by the SAM-2 package below.

---

## 1. AdaIN checkpoints (already working — skip if present)

These are what your existing `adain.py` expects. If `models/decoder.pth` and `models/vgg_normalised.pth` already exist, you're done with this section.

```bash
mkdir -p models
# decoder.pth and vgg_normalised.pth come from the original AdaIN repo:
#   https://github.com/naoto0804/pytorch-AdaIN
# Place them at:
#   models/decoder.pth
#   models/vgg_normalised.pth
```

---

## 2. MicroAST checkpoints (new — for real-time webcam)

MicroAST ships with **four tiny checkpoints** (total ~2 MB) directly inside the official repo at [`EndyWon/MicroAST/models/`](https://github.com/EndyWon/MicroAST/tree/main/models). The simplest way to get them is to sparse-clone the repo, move the files, and delete the rest.

### Option A — one-liner (recommended)

```bash
mkdir -p models/microast
git clone --depth 1 https://github.com/EndyWon/MicroAST.git /tmp/microast_repo
mv /tmp/microast_repo/models/*.pth.tar models/microast/
rm -rf /tmp/microast_repo
```

### Option B — manual download

Download each file from GitHub (right-click the "Download raw file" button on each page) and save them into `models/microast/`:

- [`content_encoder_iter_160000.pth.tar`](https://github.com/EndyWon/MicroAST/blob/main/models/content_encoder_iter_160000.pth.tar)
- [`style_encoder_iter_160000.pth.tar`](https://github.com/EndyWon/MicroAST/blob/main/models/style_encoder_iter_160000.pth.tar)
- [`modulator_iter_160000.pth.tar`](https://github.com/EndyWon/MicroAST/blob/main/models/modulator_iter_160000.pth.tar)
- [`decoder_iter_160000.pth.tar`](https://github.com/EndyWon/MicroAST/blob/main/models/decoder_iter_160000.pth.tar)

### Verify

```bash
ls -lh models/microast/
# Expected: 4 files, all with the "_iter_160000.pth.tar" suffix
```

When the app starts you should see:

```
[MicroAST] Loaded 4 checkpoints.
[MicroAST] Ready on device: mps
[App] MicroAST backend ready.
```

If `MicroAST backend ready` is missing, the app still runs — it just falls back to AdaIN-only for every tab. The backend radio will show only `AdaIN`.

---

## 3. SAM-2 for region-based style transfer (Tab 3)

Two things are needed: the `sam2` Python package and the `sam2.1_hiera_small.pt` checkpoint.

### 3a. Install the package

```bash
pip install git+https://github.com/facebookresearch/sam2.git
```

This installs both the `sam2` module and its configuration files (Hydra YAMLs live inside the package, which is why `sam2_helper.py` can reference `configs/sam2.1/sam2.1_hiera_s.yaml` as a package-relative path).

### 3b. Download the checkpoint

```bash
mkdir -p models/sam2
curl -L -o models/sam2/sam2.1_hiera_small.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
```

File is ~185 MB. If you want higher-quality masks and have the VRAM/RAM headroom, you can also grab the large checkpoint and swap the path in `gradio_app.py`:

```bash
curl -L -o models/sam2/sam2.1_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

On the M3 Pro with 18 GB unified memory, the **small** checkpoint is the right default — it gives good masks and fits comfortably alongside MicroAST and AdaIN in RAM.

### Verify

```bash
python3 -c "import sam2; print('sam2 OK')"
ls -lh models/sam2/
```

When the app starts you should see:

```
[SAM2] sam2 library found.
[SAM2] SAM2RegionSelector ready on: mps
[App] SAM2 image selector loaded.
```

If SAM-2 isn't installed, Tab 3 gracefully shows an install-instructions message instead of crashing — the other two tabs remain fully functional.

---

## 4. Final directory layout

After all three sections, your `models/` folder should look like this:

```
models/
├── decoder.pth                                    # AdaIN decoder
├── vgg_normalised.pth                             # AdaIN encoder weights
├── microast/
│   ├── content_encoder_iter_160000.pth.tar
│   ├── style_encoder_iter_160000.pth.tar
│   ├── modulator_iter_160000.pth.tar
│   └── decoder_iter_160000.pth.tar
└── sam2/
    └── sam2.1_hiera_small.pt
```

---

## 5. Launch

```bash
python main.py
# or, for a public gradio.live URL:
python main.py --share
```

Expected startup log:

```
[AdaIN] Loaded VGG encoder from: .../models/vgg_normalised.pth
[AdaIN] Loaded decoder from: .../models/decoder.pth
[AdaIN] Ready on device: mps
[App] AdaIN backend ready.
[MicroAST] Loaded 4 checkpoints.
[MicroAST] Ready on device: mps
[App] MicroAST backend ready.
[SAM2] sam2 library found.
[SAM2] SAM2RegionSelector ready on: mps
[App] SAM2 image selector loaded.
Running on local URL: http://127.0.0.1:7860
```

---

## 6. Troubleshooting

**`MicroAST checkpoints not found`** — The `.pth.tar` files aren't in `models/microast/`. The app falls back to AdaIN-only; redo Section 2.

**`SAM2 installed but checkpoint not found`** — You have the package but not the weights. Redo Section 3b.

**Webcam is still slow on AdaIN** — Expected. The AdaIN backend uses a full VGG-19 encoder per frame (~20 M parameters). Switch the backend radio on the Webcam tab to **MicroAST** (0.47 M parameters) — on your M3 Pro this should drop from multi-second-per-frame to roughly 30–60 ms per frame at 128 px. MicroAST also caches the style encoding between frames, so only the content encoder + decoder actually run per frame.

**`RuntimeError: MPS backend out of memory`** — Drop the resolution slider to 128 or 192 and avoid running the SAM-2 large checkpoint alongside. The unified memory on M3 Pro is shared between CPU and GPU, so large tensors compete with everything else.

**MicroAST output looks noisy / wrong colors** — Almost always a checkpoint-mismatch issue. Confirm all four `.pth.tar` files are the `_iter_160000` versions from the official repo, not partial/renamed files.

**Gradio port already in use** — `python main.py --port 7861`.
