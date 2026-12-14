#!/usr/bin/env bash
# Compiles nav-stack's C routines for this machine into one library, next to them.
#
#   src/native/build.sh [OUT_DIR]
#
# Writes _native.<os>-<arch>.so (for example _native.linux-aarch64.so), the
# name __init__.py loads. The module does not start without it.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here}"
cc="${CC:-cc}"
tag="$(uname -s | tr '[:upper:]' '[:lower:]')-$(uname -m)"
lib="$out/_native.$tag.so"
tmp="$lib.$$.tmp"
trap 'rm -f "$tmp"' EXIT

# -ffp-contract=off: no fused multiply-add. The ray and cell formulas round
# each multiply and add separately, as NumPy did; fusing them moves cells.
"$cc" -std=gnu11 -O3 -fPIC -shared -ffp-contract=off -fno-fast-math \
    -Wall -Wextra -o "$tmp" "$here"/*.c -lm
# Rename into place, so a process loading it never sees half a file.
mv -f "$tmp" "$lib"

echo "Wrote $lib"
