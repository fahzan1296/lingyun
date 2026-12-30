# Contributing

## Workflow

1. Branch off `master` (the default branch).
2. Use Conventional Commits: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`.
3. Make sure `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
   `cargo build`, and `cargo test` pass.
4. Open a pull request against `master`; CI must be green.

## Code style

- `cargo fmt` is mandatory (4 spaces, LF, max width 100 via rustfmt defaults).
- One file = one responsibility; avoid giant files.
- Keep tests small and deterministic, in the same file as the code (`#[cfg(test)] mod tests`).
- Do not add dependencies without prior discussion; the crate builds with `std` only for now.
