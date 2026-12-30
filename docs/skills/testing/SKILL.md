---
name: testing
description: How Lingyun tests are organised: in-file unit tests, perft reference counts, regression positions, deterministic bench, and CI gates (Rust std).
---

# Testing Playbook

## Placement

- Unit tests live in `#[cfg(test)] mod tests` inside the same file as the code.
- Cross-module tests go under `tests/` only when they exercise a public contract.

## Determinism

- Fixed seeds for PRNG/Zobrist; no wall-clock, network, filesystem or env dependence.
- Time-dependent logic (budgets) must be tested via pure functions on inputs.
- Never rely on thread scheduling in assertions.

## Perft

- Maintain a perft test with reference positions and counts (startpos, Kiwipete,
  positions 4–6 from the standard suite).
- Run perft for depth 1–5 depending on speed; keep CI under a few minutes.
- Any movegen change requires a perft run and a comment on performance impact.

## Regression tests

- Each bug fix adds a small test with the failing FEN/move.
- Mate/score checks use exact expected `score mate N` / `bestmove` where stable.

## Bench

- A fixed position list + depth defines bench nodes; store the expected node count
  in a constant and assert it in tests (update intentionally when search changes).
- `cargo test --workspace` must stay fast; heavy suites can be gated behind build options.

## CI gates

- `cargo test --workspace` must pass on ubuntu-latest.
- Cross-builds must succeed for the release targets.
