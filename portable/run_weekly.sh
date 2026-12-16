#!/usr/bin/env bash
# Weekly wrapper for cron/systemd. Usage:
#   PYTHON=/path/to/env/bin/python ./run_weekly.sh [--season-start-year YYYY]
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
export MPLBACKEND=Agg
exec "$PYTHON" perform_forecast.py "$@"
