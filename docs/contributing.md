---
layout: page
title: Contributing
permalink: /contributing/
---

# Contributing to Lingyun

Thank you for contributing to Lingyun. This document outlines the standards and workflow for all contributions.

## Table of Contents

- [Workflow](#workflow)
- [Rust Rules](#rust-rules)
- [Testing](#testing)
- [Pull Request Checklist](#pull-request-checklist)

---

## Workflow

1. **Branch** off `master` (the default branch).
2. **Implement** your change following the Rust Rules below.
3. **Verify** with `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo build --workspace`, `cargo test --workspace`, and `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`.
4. **Commit** using Conventional Commits: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`.
5. **Open a pull request** against `master`. CI must be green before review.

## Rust Rules

| Rule | Requirement |
|---|---|
| Edition | 2024, stable toolchain, `std` only |
| `unsafe` | Written safety contract + reviewer sign-off |
| Comments | Indonesian, technical terms in English |
| Identifiers | English (API names, commit messages, docs) |
| Formatting | `cargo fmt` mandatory (rustfmt defaults) |
| Linting | `cargo clippy --workspace --all-targets --all-features -- -D warnings` |
| Build | `cargo build --workspace` must pass |
| Tests | `cargo test --workspace` must pass |
| File size | Max 175 LOC per source file (recommended 150), excluding tests |
| Verification | Double verification (static + behavioral) before claiming done |

## Testing

* Unit tests in `#[cfg(test)] mod tests` in the same file.
* Deterministic: fixed seeds, no clock/network/filesystem reliance.
* Add a perft case when touching movegen.
* Add regression tests for every bug fix.

## Pull Request Checklist

- [ ] `cargo fmt --check` passes
- [ ] `cargo clippy --workspace --all-targets --all-features -- -D warnings` passes
- [ ] `cargo build --workspace` passes
- [ ] `cargo test --workspace` passes
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` passes
- [ ] CHANGELOG.md updated (if relevant)
- [ ] Documentation updated (if relevant)

## License

By contributing, you agree that your contributions will be licensed under the Apache-2.0 License.
