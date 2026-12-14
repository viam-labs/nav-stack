#!/usr/bin/env bash
# Compiles nav-stack's C routines (src/native) for this machine and packages
# the module into module.tar.gz for upload to the Viam registry.
#
# Viam's cloud build runs this once per platform in meta.json's build.arch,
# on a machine of that platform, so each package carries its own platform's
# compiled library.
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v "${CC:-cc}" >/dev/null 2>&1; then
    echo "no C compiler (${CC:-cc}): nav-stack's C routines need one to build" >&2
    exit 1
fi
src/native/build.sh

# Exclude large ONNX weights from the module archive. The module downloads
# them (tools/fetch_*_onnx.py, GitHub release assets) the first time vision
# is enabled; requirements-vision.txt is installed then too.
tar -czf module.tar.gz \
    --exclude='src/semantic/models/*.onnx' \
    --exclude='src/semantic/models/*.partial' \
    --exclude='src/semantic/models/*.stamp' \
    --exclude='**/__pycache__' \
    --exclude='*.pyc' \
    meta.json \
    requirements.txt \
    requirements-vision.txt \
    setup.sh \
    run.sh \
    src \
    sample_configs \
    scripts \
    tools

echo "Wrote module.tar.gz"
