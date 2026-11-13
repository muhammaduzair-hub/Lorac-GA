#!/bin/bash
# ScientistTwo nightly variant runner (cron job)
# Runs daily at 11 PM, rotates through variants
# Timeout: 4h 57m (safety margin for 5h limit)

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# Determine variant by weekday (0=Sun, 1=Mon, ..., 6=Sat)
DOW=$(date +%w)

case $DOW in
  1) VARIANT="v1_baseline" ;;           # Monday
  2) VARIANT="v2_pareto_fitness" ;;     # Tuesday
  3) VARIANT="v3_adaptive_mutation" ;;  # Wednesday
  4) VARIANT="v4_tail_aggregation" ;;   # Thursday
  5) VARIANT="v1_baseline" ;;           # Friday
  6) VARIANT="v5_combo_adaptive_tail" ;; # Saturday
  0) VARIANT="v2_pareto_fitness" ;;     # Sunday
esac

# Logging
LOG_DIR="$PROJECT_DIR/results/nightly_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/$(date +%Y-%m-%d_%H-%M-%S)_${VARIANT}.log"

echo "[$(date)] Starting nightly run: $VARIANT" | tee "$LOG_FILE"

# Run with timeout: 4h 57m = 17820 seconds
TIMEOUT_CMD="timeout"
if ! command -v timeout &> /dev/null; then
  # macOS: try gtimeout (from GNU coreutils)
  if command -v gtimeout &> /dev/null; then
    TIMEOUT_CMD="gtimeout"
  else
    echo "[$(date)] WARNING: timeout command not found. Install with: brew install coreutils" | tee -a "$LOG_FILE"
    TIMEOUT_CMD=""
  fi
fi

if [ -n "$TIMEOUT_CMD" ]; then
  $TIMEOUT_CMD 17820 python scripts/variant_runner.py \
    --variant "$VARIANT" \
    --budget 100 \
    2>&1 | tee -a "$LOG_FILE" || {
    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 124 ]; then
      echo "[$(date)] Timeout reached (4h 57m). Stopping gracefully." | tee -a "$LOG_FILE"
    else
      echo "[$(date)] Error: Exit code $EXIT_CODE" | tee -a "$LOG_FILE"
    fi
  }
else
  python scripts/variant_runner.py \
    --variant "$VARIANT" \
    --budget 100 \
    2>&1 | tee -a "$LOG_FILE"
fi

echo "[$(date)] Nightly run complete." | tee -a "$LOG_FILE"
