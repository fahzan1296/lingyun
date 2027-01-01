---
name: search
description: Rules for Lingyun evaluation, alpha-beta search, transposition table, move ordering, iterative deepening, and time management (Rust std).
---

# Search & Time Management Playbook

## Search structure

- Iterative deepening with aspiration windows; fall back to a full window on fail.
- Alpha-beta with PVS, null-move pruning, LMR, killer/history move ordering,
  quiescence search (captures, promotions, checks carefully). Selective quiet checks at qply==0 when stand-pat within 80 cp of beta (max 4).
- Hard stop check (`hard_ms`) and soft stop check every N nodes; never exceed the
  hard deadline once flagged.
- Node counting must be deterministic for a fixed position/depth (bench).

## Depth caps

- Depth cap comes from two sources: UCI `go depth N` and budget decision (e.g. panic
  mode). Respect the effective `max_depth`; never search deeper than allowed.
- Depth 0 means "no cap beyond internal max".

## Transposition Table

- Fixed-size table allocated once; entries store key, depth, score, bound, best move.
- Key verification uses the full key (or upper bits) to avoid collisions.
- Bench must be stable across runs with fixed hash size.

## Time management

- Budget is computed from remaining clock, increment, move overhead and ply.
- Keep a safety reserve; never spend the whole remaining clock.
- Emergency modes (low time / critical / panic) reduce both allocation and depth.
- The bot/CLI wrapper passes `wtime/btime/winc/binc/movestogo/movetime`; clamping must
  never panic for extreme values (e.g. 100 ms remaining, huge increment).

## Evaluation

- Keep eval deterministic and incremental where practical.
- Document rule interactions (e.g. endgame scaling) with tests on crafted FENs.

## Search testing

- Mate-in-N positions produce `bestmove` + `score mate N`.
- Regression suite of positions where old versions failed.
- Never ship changes that worsen bench or perft without documenting why.
- Run with `cargo test --workspace`; bench via `cargo run --release -- bench`.
