# Agent Instructions — Lingyun (Rust std)

Lingyun is a UCI chess engine specified in `Lingyun-1.md`. It is written in Rust with the
standard library (`std`), edition **2024**. This file plus `docs/skills/` and the nested
per-directory `AGENTS.md` files is the contract agents follow.

## Commands

| Task | Command |
|---|---|
| Build | `cargo build` |
| Build (release) | `cargo build --release` |
| Run | `cargo run --release --` (UCI on stdin) |
| Test | `cargo test --workspace` |
| Lint | `cargo clippy --workspace --all-targets --all-features -- -D warnings` |
| Format | `cargo fmt` |
| Format check | `cargo fmt --check` |
| Bench | `cargo run --release -- bench` (once implemented) |

CI runs `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
`cargo build --workspace`, `cargo test --workspace`, and rustdoc `-D warnings` checks on push/PR
(`.github/workflows/ci.yml`).

## Repository Layout

| Path | Role |
|---|---|
| `src/core/` | Board representation: types, bitboard, Zobrist, move, position, movegen |
| `src/nn/` | LY-Net v1 model, `.ly1` format, forward pass, training |
| `src/search/` | Search, time management, transposition table |
| `src/uci/` | UCI protocol loop and CLI surface |
| `src/main.rs` | Executable entry point |
| `docs/skills/` | Area playbooks (see index) |
| `Lingyun-1.md` | Architecture specification |

Follow `Lingyun-1.md`; do not add top-level directories outside this layout without asking.

## Architecture

- Enforce deep modular architecture: narrow module interfaces, explicit dependency direction, no god modules, no cross-module globals.
- Module dependency direction: `src/core` → `src/nn` → `src/search` → `src/uci`. Lower layers never depend upward; no circular imports. Each per-directory `AGENTS.md` declares its allowed dependencies and stays authoritative for its module boundaries.
- Per-directory `AGENTS.md` contracts stay authoritative for their module boundaries.
- Keep existing commands, layout, Rust rules, and CI gates unchanged.

## Rust Rules

- Edition 2024, stable toolchain, `std` allowed. `unsafe` only with a written safety
  contract in the enclosing module doc and a reviewer sign-off.
- Types `PascalCase`, functions/variables `snake_case`, enum variants `PascalCase`,
  file names `snake_case.rs`.
- Prefer fixed-size arrays and value types in hot paths; `std` containers are allowed
  outside hot paths but never allocate per node in search/movegen.
- Parsing (FEN, UCI, moves) returns `bool`/`Result` — never panic on untrusted input.
- `clippy -D warnings` and `cargo fmt --check` are mandatory before any PR.
- Code comments are written in Indonesian, keeping technical terms in English
  (bitboard, square, movegen, perft, castling, en passant). Identifiers, API names,
- File size: max 175 lines of code per source file (recommendation 150), not counting `#[cfg(test)]` test modules. Split files that exceed this. Pure static data tables (e.g. `src/uci/book/polyglot_keys.rs`) are exempt from this limit.
- Double verification: every change must be verified twice — once statically (clippy/build/test) and once behaviorally (run the affected test or command) — before claiming done.
- Skills/plugins/MCP: use any installed skill, plugin, or local MCP server relevant to the task before writing ad-hoc code; never skip an available capability.

## Correctness Invariants

- Move generation: pseudo-legal + legality filter; perft must match reference counts.
- Position make/unmake must restore full state exactly (`assert` in tests).
- Zobrist: incremental key equals recomputed key for every position.
- Special moves covered by tests: castling (incl. rook/king rights), en passant,
  promotion to all pieces, double push, 50-move, threefold repetition.

## Testing

- Unit tests live in `#[cfg(test)] mod tests` inside the same file.
- Tests must be deterministic: fixed seeds, no clock/network/filesystem reliance.
- Add a perft case when touching movegen; add regression tests for every bug fix.
- Keep test scopes small; `cargo test` must stay fast.

## Workflow

- Default branch is `master`; branch for changes, PR back to `master`.
- Conventional Commits (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`).
- Always update persistent context and relevant project docs after each completed change.
- Check and use the matching installed skill before ad-hoc workflows.
- PR checklist: `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
  `cargo build --workspace`, `cargo test --workspace`, update `CHANGELOG.md` when relevant.
- Never commit `target/` or binary artifacts; commit `Cargo.lock` for the binary crate.

## External References

| Need | File |
|---|---|
| Engine core rules | `docs/skills/engine-core/SKILL.md` |
| Search & time management | `docs/skills/search/SKILL.md` |
| UCI protocol contract | `docs/skills/uci/SKILL.md` |
| Testing & perft | `docs/skills/testing/SKILL.md` |
| Release & CI | `docs/skills/release/SKILL.md` |
| Architecture spec | `Lingyun-1.md` |
| Contribution guide | `CONTRIBUTING.md` |
| License | `LICENSE` (Apache-2.0) |
