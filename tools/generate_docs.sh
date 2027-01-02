#!/usr/bin/env sh

set -e

# Ensure current path is project root
cd "$(dirname "$0")/../"

uv run sphinx-apidoc --force --separate --no-toc -o docs/source qdrant_client
uv run sphinx-build docs/source docs/html
