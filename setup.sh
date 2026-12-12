#!/usr/bin/env bash
# One-time setup on macOS. Run from the project folder: bash setup.sh
set -e
PY=${PY:-python3}
$PY -c 'import sys; assert sys.version_info >= (3,10), "Need Python 3.10+ (brew install python@3.11)"'
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
pip install -e .
[ -d .git ] || git init -q
python scripts/check_env.py
