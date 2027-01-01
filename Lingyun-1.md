# Lingyun 1 Architecture Specification — LY-Net v1

> **LY-Net v1** — *Threat-Aware Affine FiLM + Triple-Head Cascade*
>
> Format: `.ly1` · Magic: `LY1` · Schema: v1

> **IMPORTANT:** This document mixes historical/research blueprint with the implemented contract. The executable truth today is the single-pass HM16-H1536-PW-OB8 evaluation described in §2.2 (table) and `src/nn/model/hm16.rs`. Sections describing the Stage cascade, Affine FiLM modulation, and Triple-Head outputs are retained design history only; they are not active until corresponding weights return.
---

## Table of Contents

1. [Overview](#1-overview)
2. [Model Formats](#2-model-formats)
3. [Network Architecture](#3-network-architecture)
4. [Evaluation Pipeline](#4-evaluation-pipeline)
5. [Threat Signal Vector](#5-threat-signal-vector)
6. [Self-Correction](#6-self-correction)
7. [Search & Playing Style](#7-search--playing-style)
8. [Quick Reference](#8-quick-reference)

---

## 1. Overview

Lingyun 1 is a UCI chess engine built in Rust (edition 2024, `std` only) with a custom neural network evaluation architecture — **LY-Net v1**.

### Core Design Principles

| Principle | Description |
|---|---|
| **Measured Tactical Aggression** | Evaluates material sacrifices, direct king attacks, and asymmetric dynamics clearly — bold without being reckless |
| **Tiered Evaluation Efficiency** | Separates computational load between quiet and critical positions adaptively |
| **High-Density Training Efficiency** | Maximizes information learned per training position |
| **Continuous Self-Correction** | Diagnoses root causes of losses and patches blind spots without forgetting core strengths |

### Five Structural Characteristics

1. **Two-Stage Cascade** — Quiet positions answered by fast path (Stage-1); sharp/critical/sacrifice positions forwarded to deep path (Stage-2)
2. **Continuous Threat Contextualization** — Single shared core network modulated smoothly by board threat signals (Affine FiLM), instead of splitting into sub-models by material thresholds
3. **Natural Quadratic Interaction** — Pairwise SCReLU activation captures piece synergy without excessive layer depth
4. **Danger-Damped Material Bias** — Base material score (PSQT) automatically dampened when king attack intensity rises
5. **Triple-Head Output** — `eval` (win-draw-loss), `sharpness` (position sharpness), `uncertainty` (evaluation confidence)

---

## 2. Model Formats

The `.ly1` format supports two model variants, selected by header flags:

### 2.1 Standard (Compact) — `LY_FILE_LEN` (~1.72 MiB)

| Property | Value |
|---|---|
| King Buckets | 12 |
| Feature Space | 768 (12 pieces × 64 squares) |
| Accumulator Width | 512 per perspective |
| Threat Vector | 32 dimensions |
| Hidden Layers | L1=64, L2=32 |
| Output Zones | 4 (smooth phase) |
| Outputs | 1 (eval) |
| Quantization | i8 weights, i16 accumulator, f32 layers |
| Checksum | FNV-1a 32-bit |

### 2.2 HM16-H1536-PW-OB8 (Stable) — `LY_FILE_LEN_HM16` (~36.03 MiB)

Stable model format shipped with Lingyun 1. This is the format used by `lingyun-model.ly1`.

| Property | Value |
|---|---|
| King Buckets | 16 (Horizontal Mirror) |
| Feature Space | 768 (12 pieces × 64 squares) |
| Accumulator Width | 1536 per perspective |
| Pairwise Pairs | 768 (1536 / 2) |
| Output Buckets | 8 (phase-based) |
| Total Parameters | ~18.9M |
| Quantization | i16 weights, i16 accumulator, i16 output |
| Activation | Pairwise ClippedReLU (QA=255) |
| Output Scale | QB=64, DIV=32512 |
| Eval Scale | 400 cp (matches `--cp-norm 400.0`) |
| Checksum | FNV-1a 32-bit |

### 2.3 Header Structure (64 bytes)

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
| 36 | 4 | Outputs (1) |
| 40 | 4 | Q-scale (256) |
| 44 | 4 | Checksum (FNV-1a) |
| 48 | 4 | Flags (bitmask) |
| 52 | 12 | Reserved |

### 2.4 Header Flags

| Flag | Bit | Value | Description |
|---|---|---|---|
| `LY_FLAG_QSCALED` | 0 | 1 | Fixed-point weight shift (S1>>16, L1>>6, L2>>6, Head>>12) |
| `LY_FLAG_FAST_SCRELU` | 1 | 2 | Bullet-style SCReLU directly on accumulator |
| `LY_FLAG_SCRELU_OB8` | 2 | 4 | SCReLU with 8 Output Phase Buckets (VNNI i16) |
| `LY_FLAG_KB4` | 3 | 8 | 4 King Input Buckets (preview) |
| `LY_FLAG_HM16_PW` | 4 | 16 | 16 King Buckets HM + Shared FT 1536 + Pairwise CReLU + OB8 |

### 2.5 Loading

The loader (`decode::load_into`) tries formats in order:

1. **HM16 (stable)** — validates `LY_FILE_LEN_HM16` with FNV-1a checksum; loads into `Hm16Weights` with 16 king buckets, 1536 accumulator width, Pairwise ClippedReLU.
2. **Compact (v1)** — validates `LY_FILE_LEN` or `LY_FILE_LEN_KB4` with FNV-1a checksum; standard 12 king buckets, 512 accumulator width.
3. **v0 (legacy)** — 40-byte header, `i8`/`f32` blocks, FNV-1a checksum. Last-resort fallback.

If no model is loaded, the engine falls back to PSQT-only evaluation.

---

## 3. Network Architecture

### 3.1 Board Representation & King-Relative Accumulator

The network views the board from two perspectives (side to move and opponent) through accumulators relative to each king's position:

| Component | Standard | HM16 | Description |
|---|---|---|---|
| Feature Space ($F$) | 768 | 768 | 12 piece types × 64 squares relative to king |
| King Buckets ($KB$) | 12 | 16 | Board mirrored horizontally so king is always on files `a`–`d` |
| Accumulator Width ($H$) | 512 | 1536 | Representation per perspective, updated incrementally |
| Finny Table | 128 entries | 64 entries | Memory-based delta refresh when king changes zone |

**King Bucket Mapping (Standard, 12 zones):**

| Rows | Zones | Description |
|---|---|---|
| Row 1 | 4 separate | Precise king position: `a1`, `b1`, `c1`, `d1` |
| Row 2 | 4 separate | Fianchetto defense and early king movement: `a2`, `b2`, `c2`, `d2` |
| Rows 3–4 | 2 combined | Wing (`a`–`b`) vs center (`c`–`d`) |
| Rows 5–8 | 2 combined | Active area and endgame: wing (`a`–`b`) vs center (`c`–`d`) |

**HM16 King Buckets (16):** Horizontal mirror with 16 zones for finer king-position resolution.

**Finny Table Refresh:** When the king changes zone or crosses the mirror axis (e.g., during castling), the network computes only piece deltas compared to the last stored state. This guarantees 100% identical results to full computation while cutting workload.

### 3.2 Threat Signal Vector ($T[32]$)

A lightweight extractor reads 32 dimensions of tactical conditions directly from the board configuration. Signals are symmetric for both sides:

| Signal Group | Dims | What It Captures |
|---|---|---|
| King-Ring Pressure | 8 | Attack intensity from Knight, Bishop, Rook, Queen on king area (both sides) |
| Pawn Shield Integrity | 2 | Completeness of pawn shield in front of each king |
| Open Files to King | 2 | Open and semi-open files directed at king corridor |
| Safe Attack Squares & King Mobility | 2 | Safe squares around king for checks or piece infiltration |
| Direct Tactical Pressure | 2 | Absolute pins on king and high-value pieces threatened by cheaper pieces |
| Aggregate King Danger Score | 2 | Non-linear index combining unique attacker count and pawn shield damage |
| Castling Asymmetry & Pawn Storm | 2 | Opposite-side castling indicator and proximity of attacking pawn advance |
| Material Imbalance & Sacrifice Context | 4 | Minor piece deficit/surplus, exchange quality, queen separately for sacrifice context |
| Piece Activity & Passed Pawns | 4 | Passed pawns (rows 5–7) and heavy piece penetration to rows 7/8 |
| Phase & Board Tension | 4 | Non-pawn phase, active piece count, capture tension, bishop pair |

### 3.3 Stage-1: Fast Early-Exit [Archived]

The fast path combines both accumulator perspectives with the threat vector $T[32]$ through a lightweight linear projection to produce four initial estimates: `eval_fast`, `sharp_fast`, `sigma_fast`, and `tactical_fast`.

Evaluation stops at Stage-1 (saving all deep layer computation) **only if**:

$$\text{sharp\_fast} < \tau_{\text{sharp}} \quad \land \quad \left(\text{eval\_fast} + M(\sigma) \le \alpha \;\lor\; \text{eval\_fast} - M(\sigma) \ge \beta\right)$$

with adaptive uncertainty-based safety margin:

$$M(\sigma) = M_{\text{base}} + k_\sigma \cdot \text{sigma\_fast}$$

### 3.4 Stage-2: Full Affine FiLM + Pairwise SCReLU + Triple-Head + Tactical Head [Archived]

Positions passing to Stage-2 are processed through the full non-linear interaction chain:

1. **Affine FiLM Modulation** — The perspective-adjusted threat vector $T^{(p)}$ is projected into scale ($\gamma^{(p)}$) and shift ($\beta^{(p)}$) factors. These dynamically change accumulator neuron sensitivity based on board danger level.

2. **Pairwise SCReLU Activation** — The first half of the accumulator is multiplied pairwise with the second half modulated by Affine FiLM (with scale bound $Q$):

   $$z^{(p)}_i = \frac{\text{clamp}\!\left(a^{(p)}_i,\, 0,\, Q\right) \cdot \text{clamp}\!\left(\frac{(Q + \gamma^{(p)}_i) \cdot a^{(p)}_{i+256}}{Q} + \beta^{(p)}_i,\, 0,\, Q\right)}{Q}$$

   Results from both perspectives are combined into a sparse activation vector.

3. **Shared Hidden Layers (`512 → 64 → 32` or `1536 → 768 → ...`):**
   - **L1** is **shared** across all game phases, receiving 100% of gradients from all training data. Zero-valued activations are skipped in small blocks for fast inference.
   - **L2** summarizes high-level spatial interactions before the output layer.

4. **Quad-Head Output with Smooth Phase Zones (`32 → 4`):**
   The final layer has phase weight groups based on piece count (with smooth transitions at phase boundaries), producing:
   - **`eval`** — Win-draw-loss probability mapped to centipawn scale
   - **`sharpness`** — Position sharpness ($0$–$128$), indicating how narrow the error margin is
   - **`uncertainty` ($\sigma$)** — Static evaluation uncertainty estimate ($0$–$128$)
   - **`tactical`** — Tactical opportunity score (centipawn, positive = tactical opportunity for side to move), computed from $T[32]$ via a lightweight linear projection in Stage-1 and/or the full non-linear L2 head in Stage-2

### 3.5 Danger-Damped PSQT

Base material and piece-placement score (PSQT) is retained as a stability anchor, but its influence weakens proportionally as king danger score rises:

$$\text{eval}_{\text{total}} = y_{\text{eval}} + d(T) \cdot \frac{\text{psqt}_{\text{own}} - \text{psqt}_{\text{opp}}}{2}$$

with damping factor:

$$d(T) = 1 - \alpha_{\text{damp}} \cdot \text{clamp}\!\left(\frac{\max(T_{\text{own danger}}, T_{\text{opp danger}})}{64},\; 0,\; 1\right)$$

When the board is calm, the material anchor works fully. When intense king attacks occur, material score influence shrinks to half, giving non-linear evaluation freedom to assess sacrifice compensation.

---

## 4. Evaluation Pipeline

### 4.1 Evaluation Pipeline

```
Position → Finny Table Refresh → both-perspective pairwise SCReLU phase bucket score → EvalOut cache
```

### 4.2 EvalCache

- **16K entries** L2-resident per worker
- Keyed by position hash
- Stores `EvalOut` fields `eval` and `early_exit` flag

### 4.3 SIMD Dispatch

Runtime dispatch based on CPU features:

| Level | Width | Instructions |
|---|---|---|
| AVX-512 | 512-bit | VNNI, BW, F |
| AVX2 | 256-bit | FMA, BMI |
| Scalar | N/A | Bit-identical fallback |

All SIMD paths produce **bit-identical** results to the scalar reference. NEON exists only as dead/unused code in `src/uci/simd` and is not part of the eval path.

---

## 5. Threat Signal Vector [Archived]

The threat extractor (`src/nn/threat/extract.rs`) computes all 32 dimensions using precomputed bitboard masks:

- `KING_BOX5` — 5×5 king attack box
- `PAWN_SHIELD` — pawn shield mask
- `FILE_MASKS` — per-file bitmasks
- `RANKS_78`, `RANKS_12` — rank masks
- `NOT_FILE_A`, `NOT_FILE_H` — file exclusion masks

All operations use `count_ones()` for O(1) population count and `unsafe` unchecked access for performance.

---

## 6. Self-Correction

### 6.1 Structural Layer: Lingyun Reflex Loop (Post-Game)

Every lost game is processed in four steps:

1. **Inflection Point Localization** — Classify root cause:
   - **Tactical Blindspot** — Sudden evaluation drop within 1–2 full moves
   - **Over-Aggression** — Sacrifice with optimistic evaluation, then refuted
   - **Positional Bleed** — Slow consistent decline over 5–8 moves without a single blunder

2. **Counterexample Harvesting** — Generate short analysis tree (4–8 ply) on two branches (wrong move + refutation, best correction). Harvest only quiet leaf positions.

3. **Anchor-Regularized Replay** — Mix 25% failure data + 75% base anchor data with weight-change penalty ($\mu \|\theta - \theta_{\text{old}}\|_2^2$).

4. **Regression Verification Gate** — Model approved only if: (a) no blunder moves on historical inflection positions, (b) no performance regression in test games.

### 6.2 Adaptive Layer: Real-Time Correction

- **Threat-Indexed Correction History** — Records consistent differences between static evaluation and deep search, grouped by king danger patterns. Corrects bias in real-time during the game.
- **Anti-Blunder Experience Memory** — Records critical losing positions and trap moves. Automatically avoids trap moves in subsequent games against the same opponent.

---

## 7. Search & Playing Style

### 7.1 Depth Allocation [Planned][Deprecated]

On calm, clearly-evaluated branches (`sharpness` and `uncertainty` low), pruning and depth reduction are applied more aggressively. Saved time is redirected to sharp, uncertain, or sacrifice-potential branches. *(Deprecated: HM16 exposes an `eval` head only; sharpness/uncertainty were removed.)*

### 7.2 Threat-Aware Quiescence & Sacrifice Tolerance

- **Selective Quiet Checks** — At quiescence, quiet checking moves are examined selectively when score is near important thresholds.
- **Material-Losing Capture Tolerance** — Captures that appear materially losing (e.g., sacrificing a piece to destroy king pawn shield) are given tolerance before pruning.

### 7.3 Phase-Decaying Contempt

During middlegame, a light penalty against draws maintains tension and initiative. This drive automatically decays to zero in endgame or when position is inferior against a stronger opponent.

---

## 8. Quick Reference

### Constants (Standard Format)

| Constant | Value | Description |
|---|---|---|
| `LY_MAGIC` | `LY1` | Model file magic |
| `LY_VERSION` | 1 | Schema version |
| `LY_KB` | 12 | King buckets |
| `LY_F` | 768 | Feature space |
| `LY_H_K` | 512 | Accumulator width |
| `LY_T_DIM` | 32 | Threat vector dimension |
| `LY_L1` | 64 | Hidden layer 1 |
| `LY_L2` | 32 | Hidden layer 2 |
| `LY_PHASE_ZONES` | 4 | Output phase zones |
| `LY_OUT` | 3 | Triple-head outputs |
| `LY_Q_SCALE` | 256 | SCReLU quantization scale |
| `LY_HEADER_LEN` | 64 | Header size (bytes) |
| `LY_FILE_LEN` | ~1.72 MiB | Standard compact format |
| `LY_FILE_LEN_KB4` | ~6.14 MiB | KB4 preview format |

### Constants (HM16 Format)

| Constant | Value | Description |
|---|---|---|
| `LY_HM16_KB` | 16 | King input buckets |
| `LY_HM16_H` | 1536 | Accumulator width |
| `LY_HM16_PAIR` | 768 | Pairwise pairs |
| `LY_HM16_OB` | 8 | Output buckets |
| `LY_HM16_QA` | 255 | ClippedReLU quantization scale |
| `LY_HM16_QB` | 64 | Output weight quantization scale |
| `LY_HM16_SCALE` | 400 | Centipawn scale |
| `LY_HM16_DIV` | 32512 | Fixed-point divisor |
| `LY_FILE_LEN_HM16` | ~36.03 MiB | HM16 format |

### Header Flags

| Flag | Bit | Value |
|---|---|---|
| `LY_FLAG_QSCALED` | 0 | 1 |
| `LY_FLAG_FAST_SCRELU` | 1 | 2 |
| `LY_FLAG_SCRELU_OB8` | 2 | 4 |
| `LY_FLAG_KB4` | 3 | 8 |
| `LY_FLAG_HM16_PW` | 4 | 16 |

---

*Lingyun 1 — LY-Net v1 · Apache-2.0 · [github.com/fahzan1296/lingyun](https://github.com/fahzan1296/lingyun)*
