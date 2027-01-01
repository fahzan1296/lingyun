#!/usr/bin/env sh
# Lingyun one-line installer
# Usage: curl -sSL https://raw.githubusercontent.com/fahzan1296/lingyun/master/install.sh | sh
set -e

REPO="fahzan1296/lingyun"
INSTALL_DIR="${INSTALL_DIR:-}"
BINARY_NAME="lingyun"

# Detect OS and architecture
OS="$(uname -s 2>/dev/null || echo "Unknown")"
ARCH="$(uname -m 2>/dev/null || echo "Unknown")"

case "$OS" in
    Linux)
        case "$ARCH" in
            x86_64) TARGET="x86_64-unknown-linux-gnu" ;;
            aarch64) TARGET="aarch64-unknown-linux-gnu" ;;
            *) echo "Unsupported architecture: $ARCH"; exit 1 ;;
        esac
        ARCHIVE_EXT="tar.gz"
        INSTALL_DIR="${INSTALL_DIR:-/usr/local/bin}"
        ;;
    Darwin)
        case "$ARCH" in
            x86_64) TARGET="x86_64-apple-darwin" ;;
            arm64) TARGET="aarch64-apple-darwin" ;;
            *) echo "Unsupported architecture: $ARCH"; exit 1 ;;
        esac
        ARCHIVE_EXT="tar.gz"
        INSTALL_DIR="${INSTALL_DIR:-/usr/local/bin}"
        ;;
    MINGW*|MSYS*|CYGWIN*|Windows*)
        TARGET="x86_64-pc-windows-msvc"
        BINARY_NAME="lingyun.exe"
        ARCHIVE_EXT="zip"
        INSTALL_DIR="${INSTALL_DIR:-$USERPROFILE/AppData/Local/Programs/Lingyun}"
        ;;
    *)
        echo "Unsupported OS: $OS"
        echo "Please download manually from https://github.com/$REPO/releases"
        exit 1
        ;;
esac

# Get latest release tag
LATEST=$(curl -sSL "https://api.github.com/repos/$REPO/releases/latest" | grep '"tag_name"' | sed -E 's/.*"([^"]+)".*/\1/')
if [ -z "$LATEST" ]; then
    echo "Failed to fetch latest release"
    exit 1
fi

echo "Installing Lingyun $LATEST for $TARGET..."

# Download archive
DOWNLOAD_URL="https://github.com/$REPO/releases/download/$LATEST/lingyun-$TARGET.$ARCHIVE_EXT"
TMP_DIR=$(mktemp -d)
if ! curl -fsSL "$DOWNLOAD_URL" -o "$TMP_DIR/lingyun.$ARCHIVE_EXT"; then
    echo "No prebuilt archive for $TARGET; building from source..."
    if ! command -v cargo >/dev/null 2>&1; then
        echo "Rust toolchain (cargo) is required for the source build."
        rm -rf "$TMP_DIR"
        exit 1
    fi
    git clone --depth 1 --branch "$LATEST" "https://github.com/$REPO.git" "$TMP_DIR/src"
    (cd "$TMP_DIR/src" && cargo build --release)
    mkdir -p "$INSTALL_DIR"
    install -m 755 "$TMP_DIR/src/target/release/$BINARY_NAME" "$INSTALL_DIR/$BINARY_NAME"
    rm -rf "$TMP_DIR"
    echo "Lingyun built and installed to $INSTALL_DIR/$BINARY_NAME"
    exit 0
fi

# Download and verify SHA-256 checksum
CHECKSUM_URL="https://github.com/$REPO/releases/download/$LATEST/lingyun-$TARGET.$ARCHIVE_EXT.sha256"
curl -fsSL "$CHECKSUM_URL" -o "$TMP_DIR/lingyun.$ARCHIVE_EXT.sha256" 2>/dev/null || true

if [ -f "$TMP_DIR/lingyun.$ARCHIVE_EXT.sha256" ]; then
    EXPECTED=$(awk '{print $1}' "$TMP_DIR/lingyun.$ARCHIVE_EXT.sha256")
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL=$(sha256sum "$TMP_DIR/lingyun.$ARCHIVE_EXT" | awk '{print $1}')
    else
        ACTUAL=$(shasum -a 256 "$TMP_DIR/lingyun.$ARCHIVE_EXT" | awk '{print $1}')
    fi
    if [ "$EXPECTED" != "$ACTUAL" ]; then
        echo "SHA-256 checksum mismatch!"
        echo "Expected: $EXPECTED"
        echo "Actual:   $ACTUAL"
        rm -rf "$TMP_DIR"
        exit 1
    fi
    echo "SHA-256 verified: $ACTUAL"
fi

# Extract
case "$ARCHIVE_EXT" in
    tar.gz)
        tar -xzf "$TMP_DIR/lingyun.$ARCHIVE_EXT" -C "$TMP_DIR"
        ;;
    zip)
        unzip -o "$TMP_DIR/lingyun.$ARCHIVE_EXT" -d "$TMP_DIR" 2>/dev/null || \
        powershell -c "Expand-Archive -Path '$TMP_DIR/lingyun.zip' -DestinationPath '$TMP_DIR' -Force"
        ;;
esac

# Install
mkdir -p "$INSTALL_DIR"
mv "$TMP_DIR/lingyun-$TARGET" "$INSTALL_DIR/$BINARY_NAME"
chmod +x "$INSTALL_DIR/$BINARY_NAME"

# Cleanup
rm -rf "$TMP_DIR"

echo "Lingyun installed to $INSTALL_DIR/$BINARY_NAME"
echo "Run 'lingyun' to start the UCI engine"
echo ""
echo "To download the model file:"
echo "  LINGYUN_MODEL=/path/to/lingyun-model.ly1 lingyun"
echo "  Or place it at models/lingyun-model.ly1"
