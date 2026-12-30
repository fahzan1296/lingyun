# Changelog

All notable changes to Lingyun are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial Rust std rewrite of Lingyun chess engine (LY-Net v1 NNUE evaluation)
- UCI host binary with `uci`, `isready`, `quit` commands
- `src/core/` — board, bitboard, Zobrist, movegen, position, PSQT
- `src/nn/` — LY-Net v1 model (`.ly1`), accumulator, threat extractor, SIMD (AVX2/AVX512/NEON/scalar)
- `src/search/` — negamax, quiescence, transposition table, pruning, time management
- `src/uci/` — UCI protocol surface, engine state, options, bench
- `docs/skills/` — agent playbooks (engine-core, search, uci, testing, release)
- `Lingyun-1.md` — architecture specification (LY-Net v1, Threat-Aware Affine FiLM + Triple-Head Cascade)
- CI: `cargo fmt --check`, `cargo clippy`, `cargo build`, `cargo test` on push/PR
- CI release: GitHub Release artifacts on `v*` tags

### Changed
- None yet

### Deprecated
- None yet

### Removed
- None yet

### Fixed
- None yet

### Security
- None yet

## [0.1.0] - 2026-12-30

### Added
- Initial scaffold: toolchain, module layout, CI gates landed
- Engine code follows `docs/skills/` playbooks

[Unreleased]: https://github.com/fahzan1296/lingyun/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/fahzan1296/lingyun/releases/tag/v0.1.0
