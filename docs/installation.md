---
layout: page
title: Installation
permalink: /installation/
---

# Installation

## Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Model Setup](#model-setup)
- [Cross-Platform Builds](#cross-platform-builds)

---

## Prerequisites

* Rust stable (1.89+)
* Git

## Installation

### One-line installer

```sh
curl -sSL https://raw.githubusercontent.com/fahzan1296/lingyun/master/install.sh | sh
```

The installer uses a matching prebuilt archive when available; otherwise it clones the release tag and builds from source with the Rust toolchain (Git and Cargo required).

### Build from source

```sh
git clone https://github.com/fahzan1296/lingyun.git
cd lingyun
cargo build --release
```

The built binary is at `target/release/lingyun`.

## Model Setup

The model file `lingyun-model.ly1` (~36 MiB) is distributed separately:

1. Download from [GitHub Releases](https://github.com/fahzan1296/lingyun/releases) or [Hugging Face](https://huggingface.co/fahzan1296/lingyun)
2. Place at `models/lingyun-model.ly1`, or
3. Set `LINGYUN_MODEL=/path/to/lingyun-model.ly1`

Without a model, the engine runs in UCI mode without NNUE evaluation.

## Cross-Platform Builds

CI provides builds for:

| Platform | Target |
|---|---|
| Linux x86_64 | `x86_64-unknown-linux-gnu` |
| Linux aarch64 | `aarch64-unknown-linux-gnu` |
| macOS Intel | `x86_64-apple-darwin` |
| macOS Apple Silicon | `aarch64-apple-darwin` |
| Windows x86_64 | `x86_64-pc-windows-msvc` |

The release workflow publishes archives for these targets when a tag is pushed. The current `lingyun-1` release has no attached binaries; use the one-line installer (source-build fallback) or build locally.
