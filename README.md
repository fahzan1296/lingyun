# Lingyun

<div align="center">

![Lingyun Banner](assests/banners/lingyun-banner.png)

**UCI chess engine with LY-Net v1 NNUE evaluation**

[![CI](https://github.com/fahzan1296/lingyun/actions/workflows/ci.yml/badge.svg)](https://github.com/fahzan1296/lingyun/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/rust-2024-orange.svg)](https://www.rust-lang.org/)
[![crates.io](https://img.shields.io/crates/v/lingyun.svg)](https://crates.io/crates/lingyun)
[![GitHub Release](https://img.shields.io/github/v/release/fahzan1296/lingyun?color=B8965A)](https://github.com/fahzan1296/lingyun/releases)

</div>

---

## Overview

Lingyun is a UCI-compatible chess engine built from scratch in **Rust** (edition 2024, `std` only) with a custom neural network architecture — **LY-Net v1** (Threat-Aware Affine FiLM + Triple-Head Cascade).

### Key Features

| Feature | Description |
|---|---|
| **LY-Net v1 NNUE** | Custom neural network with two-stage cascade evaluation |
| **Threat-Aware FiLM** | Dynamic modulation based on board danger signals |
| **Pairwise SCReLU** | Natural quadratic interaction between pieces |
| **Triple-Head Output** | `eval`, `sharpness`, `uncertainty` |
| **Danger-Damped PSQT** | Material bias automatically dampened under king attack |
| **Self-Correction** | Lingyun Reflex Loop + real-time adaptation |
| **SIMD Optimized** | AVX2, AVX-512, NEON, and scalar fallback |
| **UCI Protocol** | Full UCI support with options, bench, and pondering |

### Architecture

```
core → nn → search → uci
```

| Module | Role |
|---|---|
| `src/core/` | Board, bitboard, Zobrist, movegen, position, PSQT |
| `src/nn/` | LY-Net v1 model, accumulator, threat extractor, SIMD |
| `src/search/` | Negamax, quiescence, TT, pruning, time management |
| `src/uci/` | UCI protocol, engine state, options, bench |

## Quick Start

### Build

```sh
git clone https://github.com/fahzan1296/lingyun.git
cd lingyun
cargo build --release
```

### Run (UCI)

```sh
cargo run --release --
```

### Benchmark

```sh
cargo run --release -- bench
```

## Model

The model file `lingyun-model.ly1` (~36 MiB, ~18.9M parameters) is distributed separately:

1. Download from [GitHub Releases](https://github.com/fahzan1296/lingyun/releases) or [Hugging Face](https://huggingface.co/fahzan1296/lingyun)
2. Place at `models/lingyun-1.ly1`, or
3. Set `LINGYUN_MODEL=/path/to/lingyun-model.ly1`

Without a model, the engine runs in UCI mode without NNUE evaluation.

## UCI Options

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

## Documentation

Full documentation is available at [fahzan1296.github.io/lingyun](https://fahzan1296.github.io/lingyun/).

| Page | Content |
|---|---|
| [Installation](https://fahzan1296.github.io/lingyun/installation/) | Build from source, all platforms |
| [UCI Reference](https://fahzan1296.github.io/lingyun/uci/) | UCI protocol and engine options |
| [Model `.ly1`](https://fahzan1296.github.io/lingyun/model/) | Model format specification |
| [Architecture](https://fahzan1296.github.io/lingyun/architecture/) | LY-Net v1 details |
| [Contributing](https://fahzan1296.github.io/lingyun/contributing/) | Contribution guide |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Agent rules live in [AGENTS.md](AGENTS.md).

## License

[Apache-2.0](LICENSE)

<!-- UCI Identity -->
<!--
id name Lingyun 1.0 (LY-Net v1)
id author Fahzan Dewantara
-->
