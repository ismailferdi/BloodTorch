#!/bin/sh
# Build the native BloodTorch cdylib and copy it beside the Python package for local imports.
set -eu
cd "$(dirname "$0")/.."
mkdir -p build python/bloodtorch/lib
blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so
cp build/libbloodtorch.so python/bloodtorch/lib/libbloodtorch.so
echo "built build/libbloodtorch.so and python/bloodtorch/lib/libbloodtorch.so"
