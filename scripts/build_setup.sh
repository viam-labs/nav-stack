#!/usr/bin/env bash
# meta.json "build.setup": runs on Viam's cloud build machine before ./build.sh.
# Makes sure there is a C compiler for nav-stack's C routines (src/native).
set -euo pipefail

if command -v "${CC:-cc}" >/dev/null 2>&1; then
    echo "C compiler: $(command -v "${CC:-cc}")"
    exit 0
fi
if [ "$(uname -s)" = "Darwin" ]; then
    echo "no C compiler: install the Xcode Command Line Tools (xcode-select --install)" >&2
    exit 1
fi
sudo=""
if [ "$(id -u)" != "0" ]; then
    sudo="sudo"
fi
export DEBIAN_FRONTEND=noninteractive
$sudo apt-get update -qq
$sudo apt-get install -qy gcc libc6-dev
