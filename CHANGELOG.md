# Changelog

All notable changes to Lingyun are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial Rust std rewrite of Lingyun chess engine (LY-Net v1 NNUE evaluation)
- UCI `BookFile` option: Polyglot (`.bin`) opening book probing before search (weighted legal move selection)
- UCI `UCI_ShowWDL` option: prints `wdl <win> <draw> <loss>` (0..1000) in info lines when enabled
- UCI `Ponder`: `go ponder` runs search until `ponderhit`/`stop`, then emits `bestmove`
- Selective Quiet Checks at quiescence root (Lingyun-1.md §7.2): up to 4 quiet checking moves examined when stand-pat is within 80 cp of beta; depth-12 bench nodes 1182805 -> 1183154 (+0.03%)
- UCI host binary with `uci`, `isready`, `quit` commands
- `src/core/` — board, bitboard, Zobrist, movegen, position, PSQT
- `src/nn/` — LY-Net v1 model (`.ly1`), accumulator, threat extractor, SIMD (AVX2/AVX512/NEON/scalar)
- `src/search/` — negamax, quiescence, transposition table, pruning, time management
- `src/uci/` — UCI protocol surface, engine state, options, bench
- `docs/skills/` — agent playbooks (engine-core, search, uci, testing, release)
- `Lingyun-1.md` — architecture specification (HM16-only executable contract plus archived LY-Net research notes)
- CI: `cargo fmt --check`, workspace-wide clippy/build/test on push/PR
- CI release: GitHub Release artifacts on tags
- `tests/search.rs` mate-in-one regression suite and `tests/uci_protocol.rs` bullet-clock timing test
- `docs/bench-baseline.md` reference bench node counts for regression comparisons

### Changed
- Shipped evaluation is the single-pass HM16-H1536-PW-OB8 stable format; cascade early-exit, FiLM and learned triple-head paths are retired
- Documentation now separates archived design notes from the implemented HM16 contract
- CI gates now cover every workspace crate; legacy trainer binaries removed and workspace tests repaired after cascade retirement
- Time budget: increment share is now consistent (7/10 of increment) whether `movestogo` is supplied or not

### Deprecated
- None yet

### Removed
- Retired cascade evaluator modules (`f16path`, `stage1`, `stage2`) and unused tactical head fields
- Dead v0 `.ly1` loader, legacy compact/ext decode stubs, and unused host SIMD dispatcher helpers

### Fixed
- Time-control abort granularity: search checks soft time limit every NODE_STOP_INTERVAL nodes (1024→128) and honors move_time_ms at depth boundaries, so search no longer stops at depth 1/nodes 0 before consuming the soft/hard budget
- Enforced host stop deadline from the first iterative-deepening ply to prevent clock overruns on dense tactical search trees
- Removed stale king-danger-derived sharpness/uncertainty proxies that could arbitrarily disable light pruning and LMR
- Removed dead `sharpness`/`uncertainty` aux fields from `EvalOut` and every gate that depended on them (HM16 exposes an eval head only)
- Bullet time control: hard time budget is capped at 400 ms when the remaining clock is under 30 seconds, preventing overthinking on short clocks
- Lichess bot: challengers with the BOT title are treated as bots so the Elo filter applies
- `go infinite` ignores any clock fields (no deadline/soft budget), so the search only stops on `stop`/`ponderhit`
- UCI `position fen ...` with an invalid FEN no longer clears the board; the previous position is kept
- FEN parser rejects positions without exactly one king per side and pawns on the back ranks
- Engine starts at the standard initial position instead of an empty board
- FEN parser discards en-passant squares that have no supporting double-pushed pawn
- Invalid FEN and illegal move diagnostics are emitted as UCI `info string` lines on stdout
- `go ponder` searches on a copy of the position so the engine's stored board is not left modified after the ponder search

### Performance
- Late Move Pruning threshold: non-improving nodes use `3 + d*d` (vs improving `4 + d*d`), cutting quiet moves earlier and reducing depth-10 nodes 779,037 → 689,528
- LMR reduction bonus doubled for non-improving quiet moves, reducing depth-10 nodes 689,528 → 587,859 and depth-8 nodes 170,001 → 139,152
- LMR history bonus threshold eased from -4000 to -3000, reducing depth-10 nodes 587,859 → 560,284 and depth-8 nodes 139,152 → 138,909
- King-ring SEE tolerance restored for captures: enemy king-ring targets get wider SEE margins (-220m/-150q), cutting depth-10 nodes 495,373 → 382,236 (time ~312 → ~225 ms) while enabling aggressive sacrificial king attacks

### Security
- None yet

## [1.1] - 2026-12-31

Experimental release, version frozen at 1.1.

### Fixed
- HM16 header validation accepts released v1 weights with zeroed aux dims (20/24/28)
- EvalCache stores HM16 results as deep entries so transpositions and re-searches hit O(1)
- Continuation history is allocated and enabled during search instead of staying empty
- `setoption name EvalFile` reports `loaded`/`invalid`/`error` explicitly

## [0.1.0] - 2026-12-30

### Added
- Initial scaffold: toolchain, module layout, CI gates landed
- Engine code follows `docs/skills/` playbooks

[Unreleased]: https://github.com/fahzan1296/lingyun/compare/1.1...HEAD
[1.1]: https://github.com/fahzan1296/lingyun/compare/0.1.0...1.1
[0.1.0]: https://github.com/fahzan1296/lingyun/releases/tag/0.1.0
