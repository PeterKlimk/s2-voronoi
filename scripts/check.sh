#!/usr/bin/env bash
#
# The checks that CI runs (.github/workflows/ci.yml), for use before merging.
#
# Usage:
#   ./scripts/check.sh          lints, docs and all test variants
#   ./scripts/check.sh --full   also the weekly extended sweeps
#
# Rust 1.88 is checked if rustup has it installed.

set -euo pipefail
cd "$(dirname "$0")/.."

full=0
case "${1:-}" in
  "") ;;
  --full) full=1 ;;
  *) echo "usage: $0 [--full]" >&2; exit 2 ;;
esac

run() {
  echo "== $*"
  "$@"
}

run cargo fmt --check
run cargo clippy --all-targets -- -D warnings
run cargo clippy --all-targets --all-features -- -D warnings
run cargo clippy --all-targets --no-default-features -- -D warnings
RUSTDOCFLAGS="-D warnings" run cargo doc --no-deps --features serde,glam

run cargo test --release
run cargo test
run cargo test --profile checked
run cargo test --release --features serde,glam
run cargo test --release --no-default-features

if rustup run 1.88 cargo --version >/dev/null 2>&1; then
  # A separate directory keeps the compilers from rebuilding over each other.
  msrv="${CARGO_TARGET_DIR:-target}/msrv"
  CARGO_TARGET_DIR="$msrv" run rustup run 1.88 cargo check --features serde,glam
  CARGO_TARGET_DIR="$msrv" run rustup run 1.88 cargo check --no-default-features
else
  echo "== skipped: Rust 1.88 is not installed (rustup toolchain install 1.88)"
fi

if [ "$full" = 1 ]; then
  run cargo test --release --test adversarial fuzz -- --ignored
  run cargo test --release --test concentrated -- --ignored
  run cargo test --release --test weld_cell_survival --test small_n_geometry -- --ignored
  run cargo test --release --features manual_probes --test coincidence_probes -- --ignored
fi

echo "All checks passed."
