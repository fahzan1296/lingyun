---
layout: page
title: Architecture
permalink: /architecture/
---

# LY-Net v1 Architecture

> **NOTE:** Stage/cascade descriptions on this page are archival design material, not executed inference. The executable truth today is single-pass HM16-H1536-PW-OB8; see the normative-status warning in root `Lingyun-1.md`.


## Table of Contents

- [Overview](#overview)
- [Board Representation](#board-representation)
- [Threat Signal Vector](#threat-signal-vector)
- [Stage-1: Fast Early-Exit](#stage-1-fast-early-exit)
- [Stage-2: Full Path](#stage-2-full-path)
- [Danger-Damped PSQT](#danger-damped-psqt)
- [Module Dependency](#module-dependency)
- [Self-Correction](#self-correction)

---

## Overview

LY-Net v1 is a custom chess evaluation architecture with five characteristics:

1. **Two-Stage Evaluation (Cascade)** — Stage-1 (fast early-exit) and Stage-2 (full path)
2. **Continuous Threat Contextualization** — Affine FiLM modulation
3. **Natural Quadratic Interaction** — Pairwise SCReLU
4. **Material Bias Damping** — Danger-Damped PSQT
5. **Triple-Head Output** — `eval`, `sharpness`, `uncertainty`

## Board Representation

The network views the board from two perspectives (side to move and opponent) through accumulators relative to each king's position:

| Component | Standard | HM16 |
|---|---|---|
| Feature Space ($F$) | 768 | 768 |
| King Buckets ($KB$) | 12 | 16 |
| Accumulator Width ($H$) | 512 | 1536 |
| Finny Table | 128 entries | 64 entries |

**King Bucket Mapping (Standard, 12 zones):**

| Rows | Zones | Description |
|---|---|---|
| Row 1 | 4 separate | `a1`, `b1`, `c1`, `d1` |
| Row 2 | 4 separate | `a2`, `b2`, `c2`, `d2` |
| Rows 3–4 | 2 combined | Wing (`a`–`b`) vs center (`c`–`d`) |
| Rows 5–8 | 2 combined | Wing (`a`–`b`) vs center (`c`–`d`) |

**Finny Table Refresh:** When the king changes zone or crosses the mirror axis, the network computes only piece deltas compared to the last stored state. This guarantees 100% identical results to full computation while cutting workload.

## Threat Signal Vector

A lightweight extractor reads 32 dimensions of tactical conditions directly from the board configuration:

| Signal Group | Dims | What It Captures |
|---|---|---|
| King-Ring Pressure | 8 | Attack intensity on king area |
| Pawn Shield Integrity | 2 | Completeness of pawn shield |
| Open Files to King | 2 | Open/semi-open files to king corridor |
| Safe Attack Squares & King Mobility | 2 | Safe squares for checks/infiltration |
| Direct Tactical Pressure | 2 | Absolute pins, high-value piece threats |
| Aggregate King Danger Score | 2 | Non-linear danger index |
| Castling Asymmetry & Pawn Storm | 2 | Opposite-side castling, pawn advance |
| Material Imbalance & Sacrifice Context | 4 | Minor piece deficit/surplus, exchange, queen |
| Piece Activity & Passed Pawns | 4 | Passed pawns, heavy piece penetration |
| Phase & Board Tension | 4 | Non-pawn phase, active pieces, tension, bishop pair |

## Stage-1: Fast Early-Exit

The fast path combines both accumulator perspectives with the threat vector $T[32]$ through a lightweight linear projection to produce three initial estimates: `eval_fast`, `sharp_fast`, and `sigma_fast`.

Evaluation stops at Stage-1 **only if**:

$$\text{sharp\_fast} < \tau_{\text{sharp}} \quad \land \quad \left(\text{eval\_fast} + M(\sigma) \le \alpha \;\lor\; \text{eval\_fast} - M(\sigma) \ge \beta\right)$$

## Stage-2: Full Path

Positions passing to Stage-2 are processed through:

1. **Affine FiLM Modulation** — Threat vector projected into scale ($\gamma$) and shift ($\beta$) factors
2. **Pairwise SCReLU Activation** — Pairwise multiplication with scale bound $Q$
3. **Shared Hidden Layers** — L1 shared across all phases, L2 summarizes spatial interactions
4. **Triple-Head Output** — `eval`, `sharpness`, `uncertainty` with smooth phase zones

## Danger-Damped PSQT

$$\text{eval}_{\text{total}} = y_{\text{eval}} + d(T) \cdot \frac{\text{psqt}_{\text{own}} - \text{psqt}_{\text{opp}}}{2}$$

$$d(T) = 1 - \alpha_{\text{damp}} \cdot \text{clamp}\!\left(\frac{\max(T_{\text{own danger}}, T_{\text{opp danger}})}{64},\; 0,\; 1\right)$$

## Module Dependency

```
core → nn → search → uci
```

Lower layers never depend upward; no circular imports.

| Module | Role |
|---|---|
| `src/core/` | Board, bitboard, Zobrist, movegen, position, PSQT |
| `src/nn/` | LY-Net v1 model, accumulator, threat extractor, SIMD |
| `src/search/` | Negamax, quiescence, TT, pruning, time management |
| `src/uci/` | UCI protocol, engine state, options, bench |

### Submodule layout

```
src/
  core/position/fen/{parse,render,sanitize}.rs
  nn/model/hm16/load.rs
  search/negamax/node/{pvs.rs,ctx/{corr,stage}.rs,search_loop/{decide,order}.rs,tt_stage/legal.rs}
  search/negamax/root/iterate/depth.rs
  uci/engine/smp/{info,multipv}.rs
  uci/engine/commands/options/{mod,setoption}.rs
  uci/book/polyglot/hash.rs
```

Each source file stays within the 175-LOC limit (excluding tests); static data tables such as `uci/book/polyglot_keys.rs` are exempt.

## Self-Correction

* **Pawn-Hash Correction History** — real-time eval correction per pawn structure (4096 buckets × 2 sides, i16 fixed-point)
* **Apply/Update** — `apply_correction` at node eval, `update_correction` after a clean (non-mate) node
