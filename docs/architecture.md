---
layout: page
title: Architecture
permalink: /architecture/
---

# LY-Net v1 Architecture

Full details are in [`Lingyun-1.md`](https://github.com/fahzan1296/lingyun/blob/master/Lingyun-1.md).

## Summary

LY-Net v1 is a custom chess evaluation architecture with five characteristics:

1. **Two-Stage Evaluation (Cascade)** — Stage-1 (fast early-exit) and Stage-2 (full path)
2. **Continuous Threat Contextualization** — Affine FiLM modulation
3. **Natural Quadratic Interaction** — Pairwise SCReLU
4. **Material Bias Damping** — Danger-Damped PSQT
5. **Triple-Head Output** — `eval`, `sharpness`, `uncertainty`

## Module Dependency Direction

```
core → nn → search → uci
```

Lower layers never depend upward; no circular imports.

## Modules

| Module | Role |
|---|---|
| `src/core/` | Board, bitboard, Zobrist, movegen, position, PSQT |
| `src/nn/` | LY-Net v1 model, accumulator, threat extractor, SIMD |
| `src/search/` | Negamax, quiescence, TT, pruning, time management |
| `src/uci/` | UCI protocol, engine state, options, bench |

## Self-Correction

* **Lingyun Reflex Loop** — structural post-game correction
* **Real-Time Adaptation** — bias correction during play
