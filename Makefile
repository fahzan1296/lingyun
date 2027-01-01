# Lingyun development Makefile

.PHONY: build release test fmt clippy check bench clean

build:
	cargo build

release:
	cargo build --release

test:
	cargo test

fmt:
	cargo fmt

fmt-check:
	cargo fmt --check

clippy:
	cargo clippy --all-targets --all-features -- -D warnings

check: fmt-check clippy build test

bench:
	cargo run --release -- bench

bench-nnue:
	cargo run --release -- bench-nnue

clean:
	cargo clean

# Download model (requires curl)
download-model:
	@mkdir -p models
	@echo "Download lingyun-model.ly1 from GitHub Releases or Hugging Face"
	@echo "Place it at models/lingyun-model.ly1"
