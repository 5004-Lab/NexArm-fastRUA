#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
git submodule update --init --depth 1
python3 -m venv .venv
.venv/bin/python -m pip install -e .
printf '%s\n' 'Installed. Run .venv/bin/nexarm-fastrua doctor on the robot host.'
