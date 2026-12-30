---
name: release
description: Release flow for Lingyun: version bump, changelog, tag push, CI release artifacts, and branch/commit conventions (Rust std).
---

# Release Playbook

## Versioning

- Semantic versioning, e.g. `v0.1.0`; engine `id name` prints the same version.
- Update `CHANGELOG.md` (Keep a Changelog) before tagging.
- Tag format `vX.Y.Z` on `master`.

## Steps

1. Merge all changes into `master` with green CI.
2. Update `CHANGELOG.md` and any version constant (`CARGO_PKG_VERSION` drives `id name`).
3. `git tag vX.Y.Z && git push origin vX.Y.Z`.
4. CI builds `cargo build --release` for all targets and creates the GitHub Release
   with archives per target.

## CI reference

- CI: `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
  `cargo build`, `cargo test` on push/PR.
- Release: triggered by `v*` tags; needs `contents: write`.

## Housekeeping

- Never commit build artifacts or toolchain tarballs (`target/` is ignored).
- Keep release notes in English, factual, with breaking changes called out.
