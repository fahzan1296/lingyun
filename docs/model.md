---
layout: page
title: Model `.ly1`
permalink: /model/
---

# Model `.ly1`

Binary format for the LY-Net v1 model with header identity `LY1`.

## Specification

| Property | Value |
|---|---|
| Magic | `LY1` |
| Schema version | 1 |
| Architecture | HM16-H1536-PW-OB8 |
| King Buckets | 16 (Horizontal Mirror) |
| Accumulator width | 1536 per perspective |
| Output buckets | 8 (fine phase) |
| Total parameters | ~18.9M |
| File size | ~36 MiB |
| Checksum | FNV-1a 32-bit |

## File Structure

```
[Header 64 bytes]
  [0:3]   Magic "LY1"
  [3]     Version (1)
  [4:48]  Architecture dimensions + flags + checksum
  [48]    Flags (QSCALED, HM16_PW, etc.)
[Body]
  w_k     [16][768][1536] i8   — feature weights
  b_acc   [1536] i16           — accumulator bias
  Stage-1 / FiLM / L1 / L2 / Head weights f32
  PSQT + material tables f32
  FNV-1a checksum
```

## Loading the Model

The engine searches for the model in this order:

1. Env `LINGYUN_MODEL` (explicit path)
2. `models/lingyun-1.ly1` (default)

Without a model, the engine runs without NNUE evaluation.

## Distribution

The model is distributed separately from the source repo:

* [GitHub Releases](https://github.com/fahzan1296/lingyun/releases)
* [Hugging Face](https://huggingface.co/fahzan1296/lingyun)

Do not commit `*.ly1` to the source repo (protected by `.gitignore`).
