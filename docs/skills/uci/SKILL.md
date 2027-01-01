---
name: uci
description: UCI protocol contract for Lingyun: engine identification, options, position/go parsing, output formatting, and CLI commands (Rust std).
---

# UCI Protocol Playbook

## Startup

- Print `id name Lingyun <version>` and `id author ...`, then `uciok` on `uci`.
- Answer `isready` with `readyok` even while searching (only after stopping if needed).
- `quit` must exit cleanly, releasing the search thread.

## Commands

| Command | Behaviour |
|---|---|
| `uci` | Identify + list options + `uciok` |
| `isready` | `readyok` |
| `setoption name <n> value <v>` | Store option; validate inputs |
| `ucinewgame` | Reset TT/history state |
| `position [startpos \| fen <fen>] [moves ...]` | Rebuild position, apply moves |
| `go [wtime ... btime ... winc ... binc ... movestogo ... depth ... nodes ... movetime ... infinite]` | Start search |
| `stop` | Stop search and print `bestmove` |
| `perft <depth>` | Print perft counts (debug) |
| `bench` | Deterministic benchmark |

## Output

- Search output: `info depth <d> score cp <x> [mate <n>] nodes <n> nps <n> time <ms> pv <moves...>`.
- Always end with `bestmove <move>` (use `0000` when no legal move).
- Flush stdout after every complete response line (`io::stdout().flush()`).
- Moves are lowercase coordinate notation: `e2e4`, `e7e8q`.

## Parsing rules

- Unknown commands are ignored silently (UCI spec).
- `position ... moves` invalid move sequence → keep position before the bad move
  and log to stderr (never crash).
- Missing/odd clock values must be tolerated; default to a safe budget.
- Never read from stdin without handling partial lines; use a buffered line reader (`BufRead::lines`).

## Options (initial set)

- `Hash` (MB), `Threads` (default 1), maybe `Move Overhead` (ms).
- Unknown option names are ignored.

## Opening book (BookFile)

- `setoption name BookFile value <path>` points at a Polyglot `.bin` book.
- On `go` the engine probes the book first; a weighted legal book move is
  returned as `bestmove <move>` without starting the search.
- Book probing is skipped for `go infinite`; if no entry matches, the engine
  falls back to a normal search.

## Testing

- Feed scripted UCI sessions and assert output lines (`uciok`, `readyok`, `bestmove`).
- `perft` through UCI must match the test suite counts.
- Run with `cargo test --workspace`.
