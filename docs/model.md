---
layout: page
title: Model `.ly1`
permalink: /model/
---

# Model `.ly1`

> **NOTE:** Stage/cascade descriptions on this page are archival design material, not executed inference. The executable truth today is single-pass HM16-H1536-PW-OB8; see the normative-status warning in root `Lingyun-1.md`.


## Table of Contents

- [Specification](#specification)
- [File Structure](#file-structure)
- [Header Structure](#header-structure)
- [Header Flags](#header-flags)
- [Loading the Model](#loading-the-model)
- [Distribution](#distribution)

---

## Specification

| Property | Standard | HM16-H1536-PW-OB8 |
|---|---|---|
| Magic | `LY1` | `LY1` |
| Schema version | 1 | 1 |
| King Buckets | 12 | 16 (Horizontal Mirror) |
| Feature Space | 768 | 768 |
| Accumulator Width | 512 | 1536 |
| Threat Vector | 32 | 32 |
| Hidden Layers | L1=64, L2=32 | L1=64, L2=32 |
| Output Zones | 4 | 8 |
| Outputs | 3 | 3 |
| Total Parameters | — | ~18.9M |
| File Size | ~1.72 MiB | ~36.03 MiB |
| Checksum | FNV-1a 32-bit | FNV-1a 32-bit |

## File Structure

```
[Header 64 bytes]
  [0:3]   Magic "LY1"
  [3]     Version (1)
  [4:48]  Architecture dimensions + flags + checksum
  [48]    Flags (QSCALED, HM16_PW, etc.)
[Body]
  w_k     [KB][768][H] i8   — feature weights
  b_acc   [H] i16           — accumulator bias
  Stage-1 / FiLM / L1 / L2 / Head weights f32
  PSQT + material tables f32
  FNV-1a checksum
```

## Header Structure

| Offset | Size | Field |
|---|---|---|
| 0 | 3 | Magic `LY1` |
| 3 | 1 | Schema version (1) |
| 4 | 4 | File length (u32 LE) |
| 8 | 4 | King Buckets (12 or 16) |
| 12 | 4 | Feature space (768) |
| 16 | 4 | Accumulator width (512 or 1536) |
| 20 | 4 | Threat dimension (32) |
| 24 | 4 | L1 width (64) |
| 28 | 4 | L2 width (32) |
| 32 | 4 | Phase zones (4) |
| 36 | 4 | Outputs (3) |
| 40 | 4 | Q-scale (256) |
| 44 | 4 | Checksum (FNV-1a) |
| 48 | 4 | Flags (bitmask) |
| 52 | 12 | Reserved |

## Header Flags

| Flag | Bit | Value | Description |
|---|---|---|---|
| `LY_FLAG_QSCALED` | 0 | 1 | Fixed-point weight shift |
| `LY_FLAG_FAST_SCRELU` | 1 | 2 | Bullet-style SCReLU on accumulator |
| `LY_FLAG_SCRELU_OB8` | 2 | 4 | SCReLU with 8 Output Phase Buckets |
| `LY_FLAG_KB4` | 3 | 8 | 4 King Input Buckets (preview) |
| `LY_FLAG_HM16_PW` | 4 | 16 | 16 King Buckets HM + Shared FT 1536 + Pairwise CReLU + OB8 |

## Loading the Model

The engine searches for the model in this order:

1. Env `LINGYUN_MODEL` (explicit path)
2. `models/lingyun-model.ly1`, then `models/lingyun-1.ly1`, `lingyun-model.ly1`, `lingyun-1.ly1`

Without a model, the engine falls back to PSQT evaluation.

## Distribution

The model is distributed separately from the source repo:

* [GitHub Releases](https://github.com/fahzan1296/lingyun/releases)
* [Hugging Face](https://huggingface.co/fahzan1296/lingyun)

Do not commit `*.ly1` to the source repo (protected by `.gitignore`).
