#!/bin/sh
# Build the native library and run Python frontend tests.
set -eu
cd "$(dirname "$0")/.."
if [ ! -f build/libbloodtorch.so ]; then
  blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so
fi
PYTHONPATH=python python3 -m unittest discover -s tests/python "$@"
