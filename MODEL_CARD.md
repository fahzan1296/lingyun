---
language: en
license: apache-2.0
tags:
  - chess
  - chess-engine
  - nnue
  - neural-network
  - rust
  - uci
---

# Lingyun LY-Net v1 Model

## Model Description

LY-Net v1 is a custom neural network evaluation architecture for chess, used by the Lingyun UCI chess engine.

### Architecture

- **Name:** LY-Net v1 (Threat-Aware Affine FiLM + Triple-Head Cascade)
- **Format:** `.ly1` (magic: `LY1`)
- **Parameters:** ~18.9M
- **File Size:** ~36 MiB
- **King Buckets:** 16 (Horizontal Mirror)
- **Accumulator Width:** 1536 per perspective
- **Output Buckets:** 8 (phase-based)
- **Outputs:** `eval`, `sharpness`, `uncertainty`

### Training

- **Data:** Quiet positions (no checks, no direct captures/promotions)
- **Labeling:** WDL, sharpness (score difference between best moves), uncertainty
- **Distillation:** Stage-2 → Stage-1
- **Quantization:** i16 weights, i16 accumulator, i16 output

### Usage

```sh
LINGYUN_MODEL=/path/to/lingyun-model.ly1 ./lingyun
```

### License

Apache-2.0

### Citation

```bibtex
@software{lingyun,
  title = {Lingyun},
  author = {Fahzan Dewantara},
  year = {2026},
  url = {https://github.com/fahzan1296/lingyun}
}
```
