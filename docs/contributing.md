---
layout: page
title: Contributing
permalink: /contributing/
---

# Contributing

See [`CONTRIBUTING.md`](https://github.com/fahzan1296/lingyun/blob/master/CONTRIBUTING.md) for full details.

## Workflow

1. Branch off `master`
2. Conventional Commits: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`
3. Ensure `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo build`, `cargo test` pass
4. Open a pull request against `master`; CI must be green

## Rust Rules

* Edition 2024, stable toolchain, `std` allowed
* `unsafe` only with a written safety contract and reviewer sign-off
* Comments in Indonesian, technical terms in English
* Identifiers, API names, commit messages, and docs in English

## Testing

* Unit tests in `#[cfg(test)] mod tests` in the same file
* Deterministic: fixed seeds, no clock/network/filesystem reliance
* Add a perft case when touching movegen
* Add regression tests for every bug fix
