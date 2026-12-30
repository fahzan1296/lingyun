# Lingyun

<div align="center">

<a href="https://github.com/fahzan1296/lingyun">
  <img src="assests/banners/lingyun-banner.png" alt="Logo" width="800" height="auto">
</a>

<h3 align="center">Lingyun — UCI Chess Engine with LY-Net v1 NNUE Evaluation</h3>

<p align="center">
  A UCI-compatible chess engine built from scratch in Rust (edition 2024, std only) with a custom neural network evaluation architecture.
  <br />
  <a href="https://github.com/fahzan1296/lingyun"><strong>Explore the docs »</strong></a>
  <br />
  <br />
  <a href="https://lichess.org/@/LingyunChess">Play on Lichess</a>
  ·
  <a href="https://github.com/fahzan1296/lingyun/issues">Report Bug</a>
  ·
  <a href="https://github.com/fahzan1296/lingyun/issues">Request Feature</a>
</p>

</div>

<details>
  <summary>Table of Contents</summary>
  <ol>
    <li><a href="#about-the-project">About The Project</a></li>
    <li><a href="#built-with">Built With</a></li>
    <li><a href="#getting-started">Getting Started</a></li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#roadmap">Roadmap</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

---

## About The Project

Lingyun is a UCI-compatible chess engine built from scratch in **Rust** (edition 2024, `std` only) with a custom neural network evaluation architecture — **LY-Net v1** (Threat-Aware Affine FiLM + Triple-Head Cascade).

### Why Lingyun?

Most chess evaluation networks play too materialistically or respond slowly to sacrifices because the final score is dominated by linear piece-value summation. LY-Net v1 resolves this through:

* **Two-Stage Cascade** — Fast early-exit for quiet positions, deep path for sharp/critical positions
* **Continuous Threat Contextualization** — Single shared core modulated by board threat signals (Affine FiLM)
* **Pairwise SCReLU** — Natural quadratic interaction between pieces without excessive layer depth
* **Danger-Damped PSQT** — Material bias automatically dampened under king attack
* **Triple-Head Output** — `eval`, `sharpness`, `uncertainty`
* **Self-Correction** — Lingyun Reflex Loop + real-time adaptation

### Built With

* [Rust](https://www.rust-lang.org/) — Edition 2024, `std` only
* [SIMD](https://doc.rust-lang.org/std/arch/) — AVX-512, AVX2, NEON, and scalar fallback

---

## Getting Started

### Prerequisites

* Rust stable (1.89+)
* Git

### Installation

```sh
git clone https://github.com/fahzan1296/lingyun.git
cd lingyun
cargo build --release
```

The built binary is at `target/release/lingyun`.

### Model

The model file `lingyun-model.ly1` (~36 MiB) is distributed separately:

1. Download from [GitHub Releases][release-url] or [Hugging Face][hf-url]
2. Place at `models/lingyun-1.ly1`, or
3. Set `LINGYUN_MODEL=/path/to/lingyun-model.ly1`

Without a model, the engine runs in UCI mode without NNUE evaluation.

---

## Usage

### Run the Engine (UCI)

```sh
cargo run --release --
```

UCI commands: `uci`, `isready`, `ucinewgame`, `position`, `go`, `stop`, `setoption`, `quit`.

### Benchmark

```sh
cargo run --release -- bench
```

### UCI Options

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

## Roadmap

- [x] Rust std rewrite with LY-Net v1 architecture
- [x] UCI protocol surface (`uci`, `isready`, `quit`, `position`, `go`, `stop`)
- [x] CI/CD: fmt, clippy, build, test, cross-check
- [x] Multi-platform release builds (Linux, macOS, Windows)
- [x] GitHub Pages docs site
- [ ] Stage-2 full evaluation path completion
- [ ] UCI `setoption` full implementation
- [ ] Lichess bot bridge (`--lichess` flag)
- [ ] Self-play + Reflex Loop trainer
- [ ] crates.io publish

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for full details.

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

---

## License

Distributed under the Apache-2.0 License. See [LICENSE](LICENSE) for more information.

---

## Contact

Fahzan Dewantara — [fahzandewantara323@gmail.com](mailto:fahzandewantara323@gmail.com)

Project Link: [https://github.com/fahzan1296/lingyun](https://github.com/fahzan1296/lingyun)

Lichess Bot: [@LingyunChess](https://lichess.org/@/LingyunChess)

---

## Acknowledgments

* [Stockfish](https://stockfishchess.org/) — NNUE evaluation inspiration
* [Best-README-Template](https://github.com/othneildrew/Best-README-Template) — README structure
* [Keep a Changelog](https://keepachangelog.com/) — Changelog format

---

<p align="right"><a href="#readme-top">back to top</a></p>

---

## Reference-Style Links

[release-url]: https://github.com/fahzan1296/lingyun/releases
[hf-url]: https://huggingface.co/fahzan1296/lingyun
