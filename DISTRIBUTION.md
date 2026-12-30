# Lingyun Distribution Plan (Preparation Only)

> Status: **Preparation phase** — no real distribution (posting, release, publish) has been performed.
> User is still patching and benchmarking. This document is the playbook for when distribution is approved.

## 1. Repository Hygiene (Pre-Distribution Checklist)

- [x] `CHANGELOG.md` created (Keep a Changelog format)
- [x] `Cargo.toml` crates.io metadata added (keywords, categories, readme, license)
- [x] `.gitignore` covers `/target`, `*.ly1`, `*.log`, `models/`, `spool_lichess/`
- [x] `LICENSE` present (Apache-2.0)
- [ ] `README.md` — needs benchmark numbers, screenshots, install instructions
- [ ] `CONTRIBUTING.md` — adequate
- [ ] No `.git` repo initialized locally — needs `git init` + remote setup
- [ ] Model file (`lingyun-model.ly1`) must be distributed separately (GitHub Releases / Hugging Face), NOT committed

## 2. CI/CD

### 2.1 Workflows
- `ci.yml` — fmt, clippy, build, test, cross-check on push/PR (ubuntu-latest)
- `release.yml` — multi-platform builds on `v*` tags (Linux x86_64/aarch64, macOS x86_64/aarch64, Windows x86_64), GitHub Release
- `publish.yml` — crates.io publish on `v*` tags
- `pages.yml` — GitHub Pages docs site on push to master
- `dependabot.yml` — weekly cargo dependency updates

### 2.2 GitHub Release
- Tag `v0.1.0` on master after CI green
- Release notes from CHANGELOG.md
- Attach: binary archives per target + `lingyun-model.ly1` (or link to Hugging Face)
- Model file is 36 MiB — fits GitHub Release asset limit (2 GiB)

### 2.3 crates.io (library crate)
- `cargo publish` after metadata is complete
- Requires: `cargo login` with crates.io token
- Library is `lingyun` crate (lib.rs exists)

## 3. Model Distribution

- Primary: GitHub Releases (attach `lingyun-model.ly1`)
- Mirror: Hugging Face Hub (model card + file)
- README should link to model download
- `LINGYUN_MODEL` env var or `models/lingyun-1.ly1` path

## 4. Community Distribution (Drafts Ready)

### 4.1 Reddit
- r/chessprogramming — technical audience, engine internals
- r/rust — Rust implementation showcase
- r/chess — general chess audience (less technical)
- r/programming — broader tech audience

### 4.2 Discord
- TalkChess / CCC Discord — chess engine community
- Rust Discord — #showcase channel
- Lichess Discord — bot development

### 4.3 Forums
- TalkChess (talkchess.com) — chess programming forum
- Chess Programming Wiki (CPW) — add engine entry
- Hacker News (Show HN) — tech audience

### 4.4 Other
- Lobsters (lobste.rs) — tech community
- Dev.to / Hashnode — blog post
- Twitter/X — announcement thread

## 5. Distribution Materials (Drafts)

See `dist/` directory for draft posts and announcements.

## 6. Pre-Distribution Requirements

Before any real distribution:
1. All patches applied and benchmarked
2. `cargo test` passes (all tests green)
3. `cargo clippy --all-targets --all-features -- -D warnings` passes
4. `cargo fmt --check` passes
5. README updated with: build instructions, model download link, benchmark numbers, UCI usage
6. CHANGELOG.md finalized for v0.1.0
7. Git repo initialized and pushed to GitHub
8. Model file uploaded to GitHub Releases / Hugging Face
9. Multi-platform CI builds verified

## 7. Distribution Checklist (When Approved)

- [ ] Git init + push to GitHub
- [ ] Tag v0.1.0
- [ ] GitHub Release created with binaries + model
- [ ] crates.io publish
- [ ] Reddit posts (r/chessprogramming, r/rust)
- [ ] Discord announcements (TalkChess, Rust)
- [ ] TalkChess forum post
- [ ] CPW engine entry
- [ ] Show HN post
- [ ] Twitter/X announcement thread
