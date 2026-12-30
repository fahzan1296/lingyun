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
| `ponderhit` | Ponder hit |
| `setoption name <value> value <value>` | Set engine option |
| `d` | Display board |
| `eval` | Evaluate current position |
| `bench [depth] [threads]` | Benchmark |
| `quit` | Exit |

## Engine Options

| Option | Type | Default | Description |
|---|---|---|---|
| `Hash` | spin | 16 | Transposition table size (MB) |
| `Ponder` | check | false | Enable pondering |
| `MultiPV` | spin | 1 | Number of best variations |
| `UCI_ShowWDL` | check | false | Show WDL |
| `Contempt` | spin | 0 | Draw penalty |
| `MoveOverhead` | spin | 0 | Per-move overhead (ms) |
| `BookFile` | string | "" | Opening book path |
| `ModelFile` | string | "" | Model `.ly1` path |

## Example Session

```
uci
isready
position startpos
go wtime 300000 btime 300000
bestmove e2e4
quit
```
