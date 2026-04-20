#!/bin/zsh
set -euo pipefail

cd "/Users/jakubszafranski/Desktop/PWr - TAI/pnw3/PNW3"

cp config.yaml config.yaml.user
cp config.hop1.yaml config.yaml

.venv/bin/python -m src.main

cp config.yaml.user config.yaml
rm -f config.yaml.user
