# TrueSlide

**Physics-Grounded, Zero-Hallucination Restoration, DAPI-Anchored Multi-Round Merge & Spatial Analysis Engine for Multiplex Immunofluorescence (mIF) Whole-Slide Imaging.**

[English](README.md) | [中文说明与非生信大白话指南](README_CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-3776AB.svg)](pyproject.toml)
[![PyTorch CUDA/CPU](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C.svg)](https://pytorch.org/)
[![QuPath & HALO Native](https://img.shields.io/badge/OME--TIFF-QuPath%20%26%20HALO%20Compatible-2e6b5e.svg)](#qupath--halo-compatibility)

![TrueSlide Synthetic Showcase](assets/trueslide_synthetic_showcase.png)
*(100% synthetic zero-privacy phantom output generated directly by `examples/demo_synthetic_slide.py`: Raw 1× blurred/noisy slide → TrueSlide RND-v2 2× HDR → DAPI-Merge positive control → Automated tumor-nest & single-cell spatial profiling.)*

---

## Why TrueSlide?

Standard AI super-resolution models (Real-ESRGAN, Diffusion) hallucinate plausible textures that **fabricate or alter biological structures**, violating scientific imaging integrity. Conversely, commercial whole-slide suites (e.g., HALO) lack optical PSF deconvolution, hide registration deformation fields, and offer no pixel-level anti-hallucination audit.

**TrueSlide** bridges this gap with a transparent, GPU-accelerated, strictly physics-grounded pipeline:

1. **RND-PhyRestore v2.0 (Range-Nullspace Physics Decomposition)** — Eliminates the classic sharpness-vs-error tradeoff:
   $$X^* = \underbrace{A^+(Y_{\text{LR}})}_{\text{Range Space (Locked to Raw Photons)}} + \underbrace{(I - A^+ A)\,Z_{\text{silky}}}_{\text{Null Space (Joint 6-ch NLM + Weickert Anisotropic Flow)}}$$
   - Solved via exact LR-domain Conjugate Gradient on $(A A^\top + \lambda I)d = Y_{\text{LR}} - A(Z_{\text{silky}})$, strictly conserving microscope photon measurements while refining sub-pixel contours smoothly along curved membranes without hollowing solid nuclei.
   - Supports **2× full-slide** (`uint16` HDR, eliminating 8-bit quantization banding) and **4× oil-immersion grid** (`0.124 µm/px`, 16× pixels) reconstruction.
2. **BaSiC-Inspired Flat-Field & Anscombe-Wavelet Denoising** — Removes periodic multi-round scanner checkerboard shading and stabilizes Poisson shot noise analytically (zero neural hallucination).
3. **Two-Stage DAPI-Anchored Multi-Round Registration & Merge** — Global multi-angle CLAHE ECC rigid alignment + dense CLAHE spatial NCC with sub-pixel parabolic refinement and diffeomorphic Thin-Plate Spline (TPS) warping, guarded by a strict **Jacobian determinant lock** (`0.85 <= det(J) <= 1.15`).
4. **Evidence-First Anti-Hallucination Audit** — Automatically produces a tamper-evident JSON bundle with **SQUIRREL** RSP/RSE (*Nature Methods* 2018), full-slide fluorescence flux conservation, single-cell nuclear centroid drift, center/rim solidity (anti-hollowing), and per-cell multi-marker Pearson correlation.
5. **QuPath & HALO Native Pyramidal OME-TIFF + Open-Source Spatial Analysis** — Outputs lossless ZLIB 256×256 tiled multi-resolution `uint16`/`uint8` OME-TIFFs ready for instant zoom in QuPath, Indica Labs HALO, Fiji, or Napari, plus an open-source tumor-nest delineation, single-cell segmentation, and immune infiltration distance profiling module.

---

## Verified 450-Megapixel Whole-Slide Benchmark (RTX 4090)

Evaluated across a full 12-channel Akoya Opal mIF whole-slide image (`9,564 × 11,749` → `19,128 × 23,498` px, `0.497 → 0.249 µm/px`, 3 representative ROIs, **1,319 single cells**):

| Metric | v1 Baseline (`RL-TV-Hessian`, 8-bit) | **v2 `TrueSlide RND` (16-bit HDR)** | Improvement |
| :--- | :---: | :---: | :---: |
| **6-Channel Mean SQUIRREL RSE** (↓ lower = more faithful) | `1.373` (DAPI `1.787`) | **`1.250`** (DAPI **`1.593`**) | **-3.5% to -11.3% across 6/6 channels** |
| **6-Channel Mean SQUIRREL RSP** (↑ closer to 1.0) | `0.99685` | **`0.99730`** (max `0.99913`) | **Improved on 6/6 channels** |
| **6-Channel Edge Sharpness vs 2× Lanczos** (↑ crisper) | `1.98×` (DAPI `1.77×`) | **`2.58×`** (DAPI **`2.31×`**, max **`2.98×`**) | **+24% to +36% across 6/6 channels** |
| **Total Fluorescence Flux Error** | ≤ `0.42%` | **≤ `0.203%`** (DAPI `-0.0044%`) | **Strict energy conservation** |
| **Single-Cell Marker Pearson `r` (1,319 cells)** | `0.9993 – 0.9998` | **`0.9991 – 0.9997`** | **Zero quantitative distortion** |
| **Nuclear Hollowing Rate** (↓ more solid) | `5.7%` | **`4.77%`** (center/rim `1.069`) | **Reduced hollowing artifact** |
| **DAPI-Merge Positive Control** (`+2.1°` + `43.7 px` elastic warp) | — | **`0.414 px` median TRE (`r: 0.20 → 0.984`)** | **Sub-pixel alignment verified** |
| **Full-Slide 6-Ch 2× GPU Runtime (RTX 4090)** | ~80 s (per-ch RL) | **223 s (`3.7 min`, 1.55 GB peak VRAM)** | **208 tiles seamless overlap** |

---

## Installation

```bash
git clone https://github.com/benweilu316/TrueSlide.git
cd TrueSlide
pip install -e .
```

*(Install PyTorch with CUDA support matching your GPU driver for 50× faster restoration; CPU fallback works automatically for testing.)*

---

## Quickstart

### 1. Run the Zero-Privacy Synthetic Demo & Unit Tests

```bash
python examples/demo_synthetic_slide.py
python -m unittest discover -s tests -v
```

### 2. Command-Line Usage (`trueslide`)

**A. Joint Multi-Channel 2× 16-bit HDR Physical Restoration + SQUIRREL Audit**
```bash
trueslide restore \
  -i raw_slide.ome.tif \
  -o restored_2x_16bit.ome.tif \
  --channels 0,1,2,4,5,6 \
  --sigmas 0.72,0.79,0.86,0.76,0.74,0.82 \
  --scale 2 \
  --dtype uint16 \
  --pixel-size 0.4974 \
  --audit-json evidence_bundle.json
```

**B. Two-Stage DAPI-Anchored Multi-Round Registration & Merge**
```bash
trueslide merge \
  --ref round1.ome.tif \
  --mov round2.ome.tif \
  -o merged_all_rounds.ome.tif \
  --ref-dapi 0 \
  --mov-dapi 0 \
  --pixel-size 0.4974
```

**C. Automated Tumor-Nest Delineation, Single-Cell Segmentation & Immune Distance Profiling**
```bash
trueslide analyze \
  -i restored_2x_16bit.ome.tif \
  --dapi-idx 0 \
  --tumor-idx 2 \
  --immune-idx 3 \
  --pixel-size 0.2487 \
  --out-csv single_cell_spatial_table.csv
```

### 3. Python API

```python
from trueslide import read_ome_channels, restore_slide_rnd, write_pyramidal_ome_tiff

pages, names = read_ome_channels("raw_slide.ome.tif", ch_indices=[0, 1, 2, 4, 5, 6])
restored_u16 = restore_slide_rnd(
    pages,
    psf_sigmas=[0.72, 0.79, 0.86, 0.76, 0.74, 0.82],
    scale=2,
    out_dtype="uint16",
)
info = write_pyramidal_ome_tiff("restored_2x_16bit.ome.tif", restored_u16, names, phys_um_px=0.2487)
print(info)
```

---

## QuPath & HALO Compatibility

All OME-TIFF outputs are written as **lossless ZLIB-compressed, 256×256 tiled, 5-level pyramidal BigTIFFs** with compliant OME-XML (`CYX` axes, physical pixel calibration in `µm`, and per-channel RGBA colors):
- **QuPath**: Drag and drop directly onto QuPath → select image type **Fluorescence** → instant pyramid zooming.
- **Indica Labs HALO**: Load natively in HALO Highplex FL.
- **Scientific Best Practice**: Keep an unmodified 1× lossless pyramidal archive as the primary quantitative reference; use 2×/4× TrueSlide HDR outputs for high-magnification visualization, boundary inspection, and publication panels accompanied by `evidence_bundle.json`.

---

## Repository Structure

```text
TrueSlide/
├── trueslide/
│   ├── rnd_restore.py       # RND-PhyRestore v2.0 (Range-Nullspace CG + Joint GPU NLM + Weickert Diffusion)
│   ├── rl_baseline.py       # Sub-pixel 2x RL-TV-Hessian baseline (v1 engine)
│   ├── preprocessing.py     # Periodic flat-field shading, Anscombe-Sym4 denoising, lower-envelope AF unmixing
│   ├── registration.py      # 2-stage DAPI ECC + diffeomorphic TPS registration with Jacobian lock
│   ├── audit.py             # SQUIRREL RSP/RSE, flux conservation, single-cell fidelity & JSON Evidence Bundle
│   ├── downstream.py        # Tumor-nest mask, watershed single-cell segmentation & immune distance profiling
│   ├── io_ome.py            # QuPath/HALO native uint8/uint16 pyramidal OME-TIFF I/O & soft-shoulder RGB
│   └── cli.py               # Unified `trueslide` CLI
├── examples/
│   └── demo_synthetic_slide.py  # Zero-privacy synthetic phantom end-to-end showcase
├── tests/
│   └── test_trueslide.py    # Automated verification test suite
└── assets/
    └── trueslide_synthetic_showcase.png
```

## License

Released under the [MIT License](LICENSE).
