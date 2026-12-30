---
name: engine-core
description: Rules for Lingyun board representation, bitboards, move encoding, FEN, position state, make/unmake, Zobrist, and perft correctness (Rust std).
---

# Engine Core Playbook

## Representation

- Squares: `Square` newtype over `u8`, a1=0 .. h8=63 (little-endian rank-file); construct via `Square::from_index` and validate on parse.
- Bitboards: `Bitboard(u64)`, bit `i` = square `i`; file/rank masks precomputed with `const fn` or `OnceLock`-free static tables.
- Pieces: `Piece` enum (13 variants including `None`); avoid strings in hot paths.
- Position holds: piece array `[Piece; 64]`, side to move, castling rights, en-passant square,
  halfmove clock, fullmove number, Zobrist key, and move history for repetition.

## Move encoding

- `Move` struct: `from` (`Square`), `to` (`Square`), `promotion` (`u8` piece type), `move_type` (`u8`), `capture` (`bool`).
- Provide `to_uci` and `parse_uci` in `src/core/`; treat parsing as untrusted input (return `Option<Move>`).

## Make / Unmake

- `make_move` must update all state incrementally: piece array, castling rights
  (including rook capture on corner squares), ep square, clocks, Zobrist.
- `unmake_move` must restore exactly; test via make→unmake round trip equality.
- Never allocate in `make_move`; use fixed-size move lists (arrays or `[Move; N]` with a length).

## FEN

- Parse and validate all 6 fields; reject malformed input with `None`.
- `format_fen` must round-trip every position in tests.
- Castling rights must be clamped to actually present kings/rooks when parsing.

## Zobrist

- Generate keys at init with a fixed deterministic PRNG (SplitMix64).
- Maintain the key incrementally and verify against a full recompute in debug tests.
- Key includes: pieces, side to move, castling rights, en-passant file.

## Move generation

- Generate pseudo-legal moves, then filter with `is_legal` (king safety).
- Cover: castling (empty path + not in check + not through check), en passant
  (correct captured square + discover-check legality), promotions (4 pieces).
- Perft must match known counts for standard positions before merging.
