#!/usr/bin/env bash
set -eo pipefail

source "$(dirname "$0")/setup_env.sh"
set -u

cd "$(dirname "$0")"
exec python main.py

