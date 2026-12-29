#!/bin/sh
# Verify fixture integrity. Run from anywhere inside the repository.
set -eu
cd "$(dirname "$0")/.."
sha256sum -c fixtures/checksums.sha256
