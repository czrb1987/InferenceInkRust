#!/bin/sh
# Build the release archive for GitHub Releases: dist/inkling-<version>-macos-arm64.tar.gz (+ .sha256).
#
#   tools/release.sh            (from the repository root, clean working tree)
#
# The binary is stripped, built for macOS 14 (the shaders need Metal Shading Language 3.1), and its source
# paths are rewritten so it carries no local directory or user name: the script refuses to package it if
# $HOME or the repository path still appears in it. Shaders are compiled into the binary (include_str!),
# so the archive needs nothing else at run time; the model checkpoint is downloaded separately.
# Notes: rustc applies the last matching --remap-path-prefix, so the general $HOME rule comes first; build
# scripts and proc macros are not stripped (a stripped proc macro cannot be loaded by the compiler).
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
name="inkling-$version-macos-arm64"
out="$root/dist/$name"
cargo_home=${CARGO_HOME:-$HOME/.cargo}

rm -rf "$out" "$out.tar.gz" "$out.tar.gz.sha256"
mkdir -p "$out"

MACOSX_DEPLOYMENT_TARGET=14.0 \
CARGO_TARGET_DIR="$root/target/dist" \
CARGO_PROFILE_RELEASE_DEBUG=0 \
CARGO_PROFILE_RELEASE_STRIP=symbols \
CARGO_PROFILE_RELEASE_BUILD_OVERRIDE_STRIP=none \
RUSTFLAGS="--remap-path-prefix=$HOME=/home --remap-path-prefix=$cargo_home/registry/src=/cargo --remap-path-prefix=$root=/inkling" \
    cargo build --release --locked --target aarch64-apple-darwin

bin="$root/target/dist/aarch64-apple-darwin/release/inkling"
for leak in "$HOME" "$root" "${USER:-}"; do
    [ -n "$leak" ] || continue
    if strings "$bin" | grep -F -q -- "$leak"; then
        echo "refusing to package: the binary still contains '$leak'" >&2
        exit 1
    fi
done

cp "$bin" "$out/inkling"
cp LICENSE-MIT LICENSE-APACHE NOTICE "$out/"
python3 tools/third_party_licenses.py "$out/THIRD-PARTY-LICENSES.txt"
cat > "$out/README.txt" <<EOF
inkling $version: native Rust + Metal inference engine for Inkling 2 Mini
Apple Silicon (M1 or newer), macOS 14 or newer. Tested on 64 GB; 32 GB should be enough (estimate).
Documentation: https://github.com/czrb1987/InferenceInkRust

1. If macOS blocks the binary after download ("cannot be opened"), clear the quarantine flag once:
       xattr -d com.apple.quarantine ./inkling
2. Get the model: the LM Studio MLX 4-bit conversion of Inkling 2 Mini (see the README, "Running it").
3. Start the server and open http://127.0.0.1:8080/ in the browser:
       ./inkling serve --port 8080 --ctx 32768 --model /path/to/Inkling-2-Mini-MLX-4bit

Licensed under MIT or Apache-2.0, at your option (LICENSE-MIT, LICENSE-APACHE, NOTICE).
The licenses of the libraries compiled into the binary are in THIRD-PARTY-LICENSES.txt.
EOF

tar -C "$root/dist" -czf "$out.tar.gz" "$name"
(cd "$root/dist" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256")
ls -l "$out.tar.gz"
cat "$out.tar.gz.sha256"
