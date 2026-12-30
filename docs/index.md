---
layout: home
title: Lingyun
---

# Lingyun

UCI chess engine with **LY-Net v1** NNUE evaluation, written in Rust (edition 2024, `std` only).

## Overview

Lingyun is a UCI-compatible chess engine built from scratch with a custom neural network architecture:

* **LY-Net v1** — Threat-Aware Affine FiLM + Triple-Head Cascade
* **Model format** — `.ly1` (header `LY1`, ~36 MiB, ~18.9M parameters)
* **Two-stage evaluation** — fast early-exit (Stage-1) and full path (Stage-2)
* **Triple-head output** — `eval`, `sharpness`, `uncertainty`
* **Self-correction** — Lingyun Reflex Loop (post-game) and real-time adaptation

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

UCI commands: `uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `setoption`, `quit`.

### Model

The model file `lingyun-model.ly1` is distributed separately (GitHub Releases / Hugging Face), not committed to the source repo. Load via:

```sh
LINGYUN_MODEL=/path/to/lingyun-model.ly1 cargo run --release --
```

or place it at `models/lingyun-1.ly1`.

## Documentation

| Page | Content |
|---|---|
| [Installation](installation.md) | Build from source, all platforms |
| [UCI Reference](uci.md) | UCI protocol and engine options |
| [Model `.ly1`](model.md) | LY-Net v1 model format specification |
| [Architecture](architecture.md) | LY-Net v1 details (Lingyun-1.md) |
| [Contributing](contributing.md) | Contribution guide |

## License

Apache-2.0. See [LICENSE](https://github.com/fahzan1296/lingyun/blob/master/LICENSE).
