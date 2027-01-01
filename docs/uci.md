---
layout: page
title: UCI Reference
permalink: /uci/
---

# UCI Reference

## Table of Contents

- [Run the Engine](#run-the-engine)
- [UCI Commands](#uci-commands)
- [Engine Options](#engine-options)
- [Example Session](#example-session)

---

## Run the Engine

```sh
cargo run --release --
```

## UCI Commands

| Command | Description |
|---|---|
| `uci` | Identify engine (id name, id author, options) |
| `isready` | Check engine readiness |
| `ucinewgame` | Start a new game |
| `position startpos\|fen ... [moves ...]` | Set board position |
| `go [wtime btime winc binc movestogo movetime depth nodes infinite ...]` | Start search |
| `stop` | Stop search |
| `ponderhit` | Ends a `go ponder` search and emits `bestmove` (treated like `stop`) |
| `setoption name <value> value <value>` | Set engine option |
| `d` | Display board |
| `eval` | Evaluate current position |
| `bench [depth] [threads]` | Benchmark |
| `quit` | Exit |

## Engine Options

| Option | Type | Default | Description |
|---|---|---|---|
| `Hash` | spin | 16 | Transposition table size (MB) |
| `Threads` | spin | 1 | Worker threads |
| `Ponder` | check | false | Enable pondering (`go ponder`, `ponderhit`, `stop`) |
| `MultiPV` | spin | 1 | Number of best variations |
| `UCI_ShowWDL` | check | false | Show WDL (prints `wdl x y z` in info) |
| `Contempt` | spin | 24 | Draw penalty |
| `MoveOverhead` | spin | 20 | Per-move overhead (ms) |
| `MaxMoveTimeMs` | spin | 20000 | Hard cap per move (ms) |
| `BookFile` | string | "" | Opening book path (Polyglot `.bin`) |
| `ModelFile` | string | "" | Model `.ly1` path |
| `EvalFile` | string | `models/lingyun-model.ly1` | Model path (same as ModelFile) |

> `MultiPV` reports N best lines and may take N× time; it works with any `Threads` value (each PV is searched sequentially).

> `go infinite` ignores any clock fields (`wtime`/`btime`/`winc`/`binc`/`movestogo`/`movetime`); the search keeps running until `stop` (or `ponderhit`).

## Example Session

```
uci
isready
position startpos
go wtime 300000 btime 300000
bestmove e2e4
quit
```
