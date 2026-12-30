# Multi-stage build for Lingyun chess engine
# Stage 1: Build
FROM rust:1.89-slim AS builder

WORKDIR /app

# Copy manifests first for better caching
COPY Cargo.toml Cargo.lock ./
COPY rust-toolchain.toml ./
COPY src/ src/
COPY tools/ tools/

# Build release binary
RUN cargo build --release --bin lingyun

# Stage 2: Runtime
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy the binary from builder
COPY --from=builder /app/target/release/lingyun /usr/local/bin/lingyun

# Create non-root user
RUN useradd -m -u 1000 lingyun
USER lingyun

# Default to UCI mode
ENTRYPOINT ["lingyun"]
