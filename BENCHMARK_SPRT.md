# SPRT Benchmark Report — Lingyun Chess Engine

## Overview

SPRT (Sequential Probability Ratio Test) benchmark comparing two engine configurations
(depth 2 vs depth 6) using engine-vs-engine games played in-process.

## Methodology

- **Test**: Sequential Probability Ratio Test (SPRT)
- **Null hypothesis H0**: Engine A is not stronger than Engine B (elo diff = 0)
- **Alternative H1**: Engine A is stronger than Engine B (elo diff = elo1)
- **Error rates**: α = 0.05 (type I), β = 0.05 (type II)
- **SPRT bounds**: [−2.9444, +2.9444]
- **Opening book**: 6 standard FEN positions (same as UCI `bench` command)
- **Color alternation**: Engine A plays White on even games, Black on odd games
- **Max plies per game**: 512
- **Draw rule**: Draws contribute 0 to LLR (standard chess engine testing practice)

## Results

### Run 1 — Depth 2 (A) vs Depth 6 (B), elo1=30

| Metric | Value |
|--------|-------|
| Games played | 49 |
| W / D / L (A vs B) | 0 / 16 / 33 |
| Estimated Elo (A vs B) | −283.88 |
| Final LLR | −2.9723 |
| Lower bound | −2.9444 |
| Decision | **AcceptH0** |
| Conclusion | Depth 2 is NOT stronger than depth 6 |

### Run 2 — Depth 6 (A) vs Depth 2 (B), elo1=30

| Metric | Value |
|--------|-------|
| Games played | 43 |
| W / D / L (A vs B) | 36 / 7 / 0 |
| Estimated Elo (A vs B) | +421.01 |
| Final LLR | +2.9745 |
| Upper bound | +2.9444 |
| Decision | **AcceptH1** |
| Conclusion | Depth 6 IS stronger than depth 2 |

## Statistical Significance

Both runs crossed their respective SPRT bounds at α=β=0.05:

- Run 1: LLR −2.9723 ≤ −2.9444 → AcceptH0 (significant)
- Run 2: LLR +2.9745 ≥ +2.9444 → AcceptH1 (significant)

The SPRT framework correctly and consistently identifies the stronger engine in both directions.

## How to Reproduce

```bash
# Depth 2 vs Depth 6 (expect AcceptH0)
cargo run --example sprt -- 2 6 50 30

# Depth 6 vs Depth 2 (expect AcceptH1)
cargo run --example sprt -- 6 2 50 30
```

## Implementation

- `src/sprt/stat.rs` — SPRT statistics (bounds, LLR, expected score)
- `src/sprt/game.rs` — In-process engine-vs-engine game
- `src/sprt/harness.rs` — SPRT harness with opening book and color alternation
- `examples/sprt.rs` — Example binary
- `tests/sprt.rs` — 9 integration tests
