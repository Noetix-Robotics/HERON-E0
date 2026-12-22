#!/usr/bin/env bash
set -euo pipefail
# Application-specific rates and warmup have been resolved by launch.py.
export HERON_E0_MIN_LR="$HERON_E0_ACTION_LR"
if [[ -n "${HERON_E0_SITE_DEFAULTS:-}" ]]; then
    source "$HERON_E0_SITE_DEFAULTS"
fi
# Use the recorded LR floor only for historical reproductions.
export HERON_E0_MIN_LR="${HISTORICAL_FLOOR:-$HERON_E0_MIN_LR}"
exec "$@"
