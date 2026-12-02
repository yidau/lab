#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

base_python="${1:-python3}"
if [[ ! -x .venv/bin/python ]]; then
    "$base_python" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
if [[ ! -e .env ]]; then
    (umask 077; set -o noclobber; cat .env.example > .env)
fi
.venv/bin/python models_setup.py --models-dir models
