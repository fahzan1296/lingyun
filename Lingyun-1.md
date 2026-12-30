# Lingyun 1 Architecture Specification — LY-Net v1

> **LY-Net v1** — *Threat-Aware Affine FiLM + Triple-Head Cascade*
>
> Format: `.ly1` · Magic: `LY1` · ~18.9M parameters · ~36 MiB

---

## Table of Contents

1. [Design Philosophy](#1-design-philosophy)
2. [Network Architecture](#2-network-architecture)
3. [Model Format (`.ly1`)](#3-model-format-ly1)
4. [Training Methodology](#4-training-methodology)
5. [Self-Correction](#5-self-correction)
6. [Search & Playing Style](#6-search--playing-style)

---

## 1. Design Philosophy

Lingyun 1 is built from scratch as an independent entity with four core philosophical pillars:

| Pillar | Description |
|---|---|
| **Measured Tactical Aggression** | Evaluates material sacrifices, direct king attacks, and asymmetric dynamics clearly — bold without being reckless |
| **Tiered Evaluation Efficiency** | Separates computational load between quiet and critical positions adaptively |
| **High-Density Training Efficiency** | Maximizes information learned per training position |
| **Continuous Self-Correction** | Diagnoses root causes of losses and patches blind spots without forgetting core strengths |

### Five Structural Characteristics

Modern chess evaluation networks tend to play too materialistically or respond slowly to sacrifices because the final score is dominated by linear piece-value summation. Conversely, overly large networks waste training data and slow down deep tree search.

LY-Net v1 resolves this tension through five structural characteristics:

1. **Two-Stage Cascade** — Quiet positions are answered by a fast path (Stage-1); sharp, critical, or sacrifice-heavy positions are forwarded to a deep path (Stage-2)
2. **Continuous Threat Contextualization** — Instead of splitting into multiple sub-models by material thresholds (which fragments training data and causes score jumps), LY-Net v1 uses a single shared core network modulated smoothly by board threat signals (Affine FiLM)
3. **Natural Quadratic Interaction** — Through Pairwise SCReLU activation, the network naturally captures piece synergy (e.g., active minor piece + damaged opponent pawn shield) without excessive layer depth
4. **Danger-Damped Material Bias** — Base material score (PSQT) is automatically dampened when king attack intensity rises, giving non-linear evaluation room to assess sacrifice compensation objectively
5. **Triple-Head Output** — Beyond evaluating who is winning (`eval`), the network measures position sharpness (`sharpness`) and its own evaluation uncertainty (`uncertainty`)

---

## 2. Network Architecture

### 2.1 Board Representation & King-Relative Accumulator

The network views the board from two perspectives (side to move and opponent) through a pair of accumulators relative to each king's position:

| Component | Value | Description |
|---|---|---|
| Feature Space ($F$) | 768 | Encodes all 12 piece types × 64 squares relative to king position |
| King Buckets ($KB$) | 12 | Board mirrored horizontally so king is always on the left (files `a`–`d`) |
| Accumulator Width ($H_K$) | 512 | Compact yet dense representation per perspective, updated incrementally |
| Finny Table | 48 entries | Memory-based delta refresh when king changes zone or crosses mirror axis |

**King Bucket Mapping (12 zones):**

| Rows | Zones | Description |
|---|---|---|
| Row 1 | 4 separate | Precise king position: `a1`, `b1`, `c1`, `d1` (short/long castling, corner) |
| Row 2 | 4 separate | Fianchetto defense and early king movement: `a2`, `b2`, `c2`, `d2` |
| Rows 3–4 | 2 combined | Wing (`a`–`b`) vs center (`c`–`d`) |
| Rows 5–8 | 2 combined | Active area and endgame: wing (`a`–`b`) vs center (`c`–`d`) |

**Finny Table Refresh:** When the king changes zone or crosses the mirror axis (e.g., during castling), the network does not recompute the entire board from scratch. Instead, it computes only the piece deltas compared to the last stored state for the `[perspective][mirror][king zone]` pair. This guarantees 100% identical results to full computation while cutting workload when the king moves.

### 2.2 Threat Signal Vector ($T[32]$)

Before main evaluation, a lightweight extractor reads 32 dimensions of tactical conditions directly from the board configuration. Signals are symmetric for both sides:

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

### 2.3 Stage-1: Threat-Aware Fast Early-Exit

The fast path combines both accumulator perspectives with the threat vector $T[32]$ through a lightweight linear projection to produce three initial estimates: `eval_fast`, `sharp_fast`, and `sigma_fast`.

Evaluation stops at Stage-1 (saving all deep layer computation) **only if**:

$$\text{sharp\_fast} < \tau_{\text{sharp}} \quad \land \quad \left(\text{eval\_fast} + M(\sigma) \le \alpha \;\lor\; \text{eval\_fast} - M(\sigma) \ge \beta\right)$$

with adaptive uncertainty-based safety margin:

$$M(\sigma) = M_{\text{base}} + k_\sigma \cdot \text{sigma\_fast}$$

By including threat signals and uncertainty from Stage-1, positions with sudden attack or sacrifice potential are not incorrectly pruned.

### 2.4 Stage-2: Full Affine FiLM + Pairwise SCReLU + Triple-Head

Positions passing to Stage-2 are processed through the full non-linear interaction chain:

1. **Affine FiLM Modulation** — The perspective-adjusted threat vector $T^{(p)}$ is projected into scale ($\gamma^{(p)}$) and shift ($\beta^{(p)}$) factors. These dynamically change accumulator neuron sensitivity based on board danger level.

2. **Pairwise SCReLU Activation** — The first half of the accumulator ($a^{(p)}_{0..255}$) is multiplied pairwise with the second half ($a^{(p)}_{256..511}$) modulated by Affine FiLM (with scale bound $Q$):

   $$z^{(p)}_i = \frac{\text{clamp}\!\left(a^{(p)}_i,\, 0,\, Q\right) \cdot \text{clamp}\!\left(\frac{(Q + \gamma^{(p)}_i) \cdot a^{(p)}_{i+256}}{Q} + \beta^{(p)}_i,\, 0,\, Q\right)}{Q}$$

   Results from both perspectives are combined into a sparse 512-dimensional activation vector.

3. **Shared Hidden Layers (`512 → 64 → 32`):**
   - **L1** (64 neurons) is **shared** across all game phases, receiving 100% of gradients from all training data. Zero-valued activations are skipped in small blocks for fast inference.
   - **L2** (32 neurons) summarizes high-level spatial interactions before the output layer.

4. **Triple-Head Output with 4 Smooth Phase Zones (`32 → 3`):**
   The final layer has 4 phase weight groups based on piece count (with smooth transitions at phase boundaries), producing:
   - **`eval`** — Win-draw-loss probability mapped to centipawn scale
   - **`sharpness`** — Position sharpness ($0$–$128$), indicating how narrow the error margin is
   - **`uncertainty` ($\sigma$)** — Static evaluation uncertainty estimate ($0$–$128$)

### 2.5 Danger-Damped PSQT

Base material and piece-placement score (PSQT) is retained as a stability anchor, but its influence weakens proportionally as king danger score rises:

$$\text{eval}_{\text{total}} = y_{\text{eval}} + d(T) \cdot \frac{\text{psqt}_{\text{own}} - \text{psqt}_{\text{opp}}}{2}$$

with damping factor:

$$d(T) = 1 - \alpha_{\text{damp}} \cdot \text{clamp}\!\left(\frac{\max(T_{\text{own danger}}, T_{\text{opp danger}})}{64},\; 0,\; 1\right)$$

When the board is calm, the material anchor works fully. When intense king attacks occur, material score influence shrinks to half, giving non-linear evaluation freedom to assess sacrifice compensation.

---

## 3. Model Format (`.ly1`)

Each trained Lingyun 1 model is packaged as a single self-contained `.ly1` file with header identity `LY1`.

### Header

| Field | Size | Description |
|---|---|---|
| Magic | 3 bytes | `LY1` |
| Version | 1 byte | Schema version (1) |
| Dimensions | 36 bytes | Architecture dimensions ($KB=12, F=768, H_K=512, T=32, L1=64, L2=32, 4$ output zones, $3$ outputs) |
| Q-scale | 4 bytes | Quantization scale (256) |
| Checksum | 4 bytes | FNV-1a 32-bit integrity verification |
| Flags | 4 bytes | Feature flags (QSCALED, FAST_SCRELU, SCRELU_OB8, KB4, HM16_PW) |
| Reserved | 12 bytes | Future use |

### Parameter Distribution (~18.9M parameters, ~36 MiB)

| Component | Share | Size | Contents |
|---|---|---|---|
| Feature & Material Anchor | ~98.8% | ~35.6 MiB | `w_k` (factorized weights), accumulator bias, `w_psqt` table |
| Active Evaluation Path | ~1.2% | ~54 KiB | Stage-1 weights, Affine FiLM matrices, L1, L2, Triple-Head |

The extremely compact active path makes daily evaluation feel lightweight and responsive.

### Supported Variants

| Variant | File Size | Description |
|---|---|---|
| Standard (12 KB) | ~1.72 MiB | Compact quantized format |
| HM16-H1536-PW-OB8 | ~36.03 MiB | 16 King Buckets, 1536 accumulator, Pairwise ClippedReLU, 8 Output Buckets |
| KB4 Preview | ~6.14 MiB | 4 King Input Buckets (preview) |

---

## 4. Training Methodology

Training focuses on **information density per position** rather than raw data volume.

### 4.1 Virtual Feature Factorization

During training, feature weights are split into two components: general piece knowledge across the board plus zone-specific adjustments per king bucket:

$$W_{\text{zone}, f} = W_{\text{general}, f} + \Delta W_{\text{zone}, f}$$

This solves data scarcity for unusual king positions (e.g., king in the center during counterattacks), because knowledge updates still flow through $W_{\text{general}}$. After training, both components are merged into a single table, adding no inference overhead.

### 4.2 Data Curation & Objective Labeling

1. **Quiet Position Filtering** — Training data is filtered to only include positions without checks and without direct captures/promotions as the best move. This ensures the network learns structural value and medium-term compensation, not momentary tactical noise.

2. **Sound vs. Unsound Sacrifice Balance** — The corpus deliberately balances successful sacrifices (material deficit but evaluation advantage) with failed sacrifices (material deficit and losing). This balance forms the disciplined aggressive playing style.

3. **Objective Sharpness Target (`sharpness`)** — Labeled based on the score difference between the first and second best moves ($|\text{eval}(PV_1) - \text{eval}(PV_2)|$) and the difference between shallow and deep evaluation. Positions with only one saving/mating move automatically receive the highest sharpness value.

4. **Uncertainty Target (`uncertainty`)** — Trained directly to predict the absolute difference between the network's own guess and the reference value.

### 4.3 Internal Distillation & Hard Sample Focus

- **Stage-2 to Stage-1 Distillation** — Stage-1 fast path is trained not only to follow reference labels but also to mimic Stage-2 deep path output:

  $$\mathcal{L}_{S1} = (1 - \lambda)\,\mathcal{L}_{\text{WDL}}(y_{S1}, y^*) + \lambda\,\mathcal{L}_{\text{Huber}}\!\left(y_{S1},\; \text{stopgrad}(y_{S2})\right)$$

  This alignment makes early-exit decisions highly accurate.

- **Active Surprise Sampling** — After warmup, training allocates a larger portion to positions where the network still frequently guesses wrong (especially sacrifice and counterattack positions), so training time is not wasted on simple positions.

- **Quantization-Aware Training & Weight Averaging** — Uses exponential moving average (EMA) for stability, and simulates quantization effects from mid-training onward to prevent quality degradation when packaging to `.ly1`.

---

## 5. Self-Correction

When Lingyun 1 loses to a stronger opponent, the loss is treated as a high-value learning signal through two correction layers: **structural post-game correction** and **real-time in-game adaptation**.

### 5.1 Structural Layer: Lingyun Reflex Loop (Post-Game)

Every lost game (or failure to convert an advantage) is systematically processed in four steps:

1. **Inflection Point Localization** — The internal evaluation trace is scanned to classify the root cause:
   - **Tactical Blindspot** — Sudden evaluation drop within 1–2 full moves
   - **Over-Aggression** — Lingyun sacrifices material with optimistic evaluation, then is refuted by the opponent
   - **Positional Bleed** — Slow but consistent evaluation decline over 5–8 consecutive moves without a single large blunder (indicating static evaluation bias)

2. **Counterexample Harvesting** — From the inflection point, a short analysis tree (4–8 ply) is generated on two branches: the branch with Lingyun's wrong move plus opponent's refutation, and the branch with the best correction move. **Only quiet leaf positions** from both branches are harvested. This way, the network learns the *real consequences* of its mistakes without being contaminated by noisy tactical positions.

3. **Anchor-Regularized Replay** — Harvested positions are collected in a Failure Replay Buffer. During corrective updates, each batch mixes **25% failure data + 75% base anchor data**, with a weight-change penalty against the previous model ($\mu \|\theta - \theta_{\text{old}}\|_2^2$). This ensures blind spots are patched without erasing general understanding or extinguishing the aggressive playing style.

4. **Regression Verification Gate** — The corrected model is only approved after passing two tests: (a) no longer choosing blunder moves on the entire historical inflection-point position set, and (b) no performance regression in test games against the previous version.

### 5.2 Adaptive Layer: Real-Time Correction During & Between Games

- **Threat-Indexed Correction History** — During an ongoing game, the engine records consistent differences between static network evaluation and deep search results, grouped by king danger patterns. If against a strong opponent a certain attack pattern is consistently overestimated by the network, the engine directly corrects this bias for the remaining moves in the same game.

- **Anti-Blunder Experience Memory** — Critical losing positions and trap moves to avoid can be recorded separately as experience memory. If the same opponent steers the game toward the same trap pattern in a subsequent game, the engine automatically avoids the trap move or deepens analysis specifically for that pattern.

---

## 6. Search & Playing Style

LY-Net v1 evaluation works in concert with search strategy to form Lingyun 1's sharp, active, and unpredictable playing identity:

### 6.1 Depth Allocation Based on Sharpness & Uncertainty

On branches that are calm and clearly evaluated by the network (`sharpness` and `uncertainty` low), pruning and depth reduction are applied more aggressively. The saved time budget is fully redirected to deepen sharp, uncertain, or sacrifice-potential branches.

### 6.2 Threat-Aware Quiescence & Sacrifice Tolerance

- **Selective Quiet Checks** — At the search frontier (quiescence), quiet checking moves are still examined selectively when the score is near important thresholds, ensuring checkmate and fork patterns are not missed.
- **Material-Losing Capture Tolerance** — Captures that appear materially losing (e.g., sacrificing a piece or exchange to destroy the opponent's king pawn shield) are given tolerance so they are not immediately pruned before their compensation can be calculated.

### 6.3 Phase-Decaying Contempt

During middlegame when the board is still full of pieces, Lingyun 1 applies a light penalty against move repetition/draws to tend toward maintaining tension and seeking initiative. However, this drive automatically decays to zero when entering endgame or when the position is evaluated as inferior against a stronger opponent, keeping the engine realistic when defending.

---

## Appendix: Quick Reference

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
| `LY_FILE_LEN_HM16` | ~36.03 MiB | HM16-H1536-PW-OB8 format |

---

*Lingyun 1 — LY-Net v1 · Apache-2.0 · [github.com/fahzan1296/lingyun](https://github.com/fahzan1296/lingyun)*
