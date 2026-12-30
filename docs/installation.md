---
layout: page
title: Installation
permalink: /installation/
---

# Installation

## Prerequisites

* Rust stable (1.89+)
* Git

## Build from Source

```sh
git clone https://github.com/fahzan1296/lingyun.git
cd lingyun
cargo build --release
```

The built binary is at `target/release/lingyun`.

## Cross-Platform

CI provides builds for:

| Platform | Target |
|---|---|
| Linux x86_64 | `x86_64-unknown-linux-gnu` |
| Linux aarch64 | `aarch64-unknown-linux-gnu` |
| macOS Intel | `x86_64-apple-darwin` |
| macOS Apple Silicon | `aarch64-apple-darwin` |
| Windows x86_64 | `x86_64-pc-windows-msvc` |

Download from [GitHub Releases](https://github.com/fahzan1296/lingyun/releases).

## Model

The model file `lingyun-model.ly1` (~36 MiB) is distributed separately:

1. Download from [GitHub Releases](https://github.com/fahzan1296/lingyun/releases) or [Hugging Face](https://huggingface.co/fahzan1296/lingyun)
2. Place it at `models/lingyun-1.ly1`, or
3. Set path via env `LINGYUN_MODEL`

```sh
LINGYUN_MODEL=/path/to/lingyun-model.ly1 ./target/release/lingyun
```

Without a model, the engine runs in UCI mode without NNUE evaluation.
