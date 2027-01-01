---
layout: page
title: Lingyun
---

# Lingyun

> **NOTE:** Stage/cascade descriptions on this page are archival design material, not executed inference. The executable truth today is single-pass HM16-H1536-PW-OB8; see the normative-status warning in root `Lingyun-1.md`.



![Lingyun Banner](assets/banners/lingyun-banner.svg)

**UCI chess engine with LY-Net v1 NNUE evaluation**

[![CI](https://github.com/fahzan1296/lingyun/actions/workflows/ci.yml/badge.svg)](https://github.com/fahzan1296/lingyun/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/fahzan1296/lingyun?color=B8965A&style=flat-square)](https://github.com/fahzan1296/lingyun/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square)](https://opensource.org/licenses/Apache-2.0)
[![Rust](https://img.shields.io/badge/rust-2024-orange.svg?style=flat-square)](https://www.rust-lang.org/)
[![crates.io](https://img.shields.io/crates/v/lingyun.svg?style=flat-square)](https://crates.io/crates/lingyun)
[![Lichess](https://img.shields.io/badge/Lichess-@LingyunChess-000000?style=flat-square&logo=lichess)](https://lichess.org/@/LingyunChess)


---

## ✨ Features

| Feature | Description |
|---|---|
| **LY-Net v1 NNUE** | Custom neural network with single-pass HM16-H1536-PW-OB8 evaluation |
| **Threat-Aware FiLM** | Archival design concept; not in the single-pass HM16 execution path |
| **Pairwise SCReLU** | Pairwise ClippedReLU interaction in the active HM16 path |
| **Triple-Head Output** | Archival design concept; not in the single-pass HM16 execution path |
| **Danger-Damped PSQT** | Archival design concept; not in the single-pass HM16 execution path |
| **Self-Correction** | Pawn-hash correction history with real-time eval adaptation |
| **SIMD Optimized** | AVX-512, AVX2, and scalar fallback in the eval path |
| **UCI Protocol** | UCI support with options, bench, MultiPV, and `go ponder` (predicts the reply and stops on `ponderhit`/`stop`) |
| **Lichess Bot** | Play against Lingyun on Lichess |

---

## 🏗️ Architecture

```
core → nn → search → uci
```

| Module | Role |
|---|---|
| `src/core/` | Board, bitboard, Zobrist, movegen, position, PSQT |
| `src/nn/` | LY-Net v1 model, accumulator, threat extractor, SIMD |
| `src/search/` | Negamax, quiescence, TT, pruning, time management |
| `src/uci/` | UCI protocol, engine state, options, bench |

---

## 🚀 Quick Start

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

### Model

The model file `lingyun-model.ly1` (~36 MiB) is distributed separately:

1. Download from [GitHub Releases](https://github.com/fahzan1296/lingyun/releases) or [Hugging Face](https://huggingface.co/fahzan1296/lingyun)
2. Place at `models/lingyun-model.ly1`, or
3. Set `LINGYUN_MODEL=/path/to/lingyun-model.ly1`

Without a model, the engine runs in UCI mode without NNUE evaluation.

---

## 🎮 Play on Lichess

Challenge Lingyun on Lichess: **[@LingyunChess](https://lichess.org/@/LingyunChess)**

---

## 📖 UCI Options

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

### Example Session

```
uci
isready
position startpos
go wtime 300000 btime 300000
bestmove e2e4
quit
```

---

## 📚 Documentation

Full documentation is available at [fahzan1296.github.io/lingyun](https://fahzan1296.github.io/lingyun/).

| Page | Content |
|---|---|
| [Installation](https://fahzan1296.github.io/lingyun/installation/) | Build from source, all platforms |
| [UCI Reference](https://fahzan1296.github.io/lingyun/uci/) | UCI protocol and engine options |
| [Model `.ly1`](https://fahzan1296.github.io/lingyun/model/) | Model format specification |
| [Architecture](https://fahzan1296.github.io/lingyun/architecture/) | LY-Net v1 details |
| [Contributing](https://fahzan1296.github.io/lingyun/contributing/) | Contribution guide |

---

## 🤝 Contributing

See [CONTRIBUTING.md](contributing/) for full details.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'feat: Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Rust Rules

* Edition 2024, stable toolchain, `std` allowed
* `unsafe` only with a written safety contract and reviewer sign-off
* Comments in Indonesian, technical terms in English
* Identifiers, API names, commit messages, and docs in English
* `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo build`, `cargo test` must pass

## 🏆 Top Contributors

<a href="https://github.com/fahzan1296/lingyun/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=fahzan1296/lingyun" alt="Contributors" />
</a>

Made with [contrib.rocks](https://contrib.rocks).

---

## 📄 License

Distributed under the Apache-2.0 License. See [LICENSE](https://github.com/fahzan1296/lingyun/blob/master/LICENSE) for more information.

---

## 📬 Contact

Fahzan Dewantara — [fahzandewantara323@gmail.com](mailto:fahzandewantara323@gmail.com)

Project Link: [https://github.com/fahzan1296/lingyun](https://github.com/fahzan1296/lingyun)

Lichess Bot: [@LingyunChess](https://lichess.org/@/LingyunChess)

---

## 🙏 Acknowledgments

* [Stockfish](https://stockfishchess.org/) — NNUE evaluation inspiration
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template) — README structure
* [Keep a Changelog](https://keepachangelog.com/) — Changelog format

---


**Lingyun 1 — LY-Net v1 · Apache-2.0 · [github.com/fahzan1296/lingyun](https://github.com/fahzan1296/lingyun)**

