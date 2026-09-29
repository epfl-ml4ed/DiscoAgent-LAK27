#!/usr/bin/env bash
# Stage 1: Context Discovery -> learning_process.md
set -e

SYSTEM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROMPTS="$SYSTEM_DIR/prompts.json"

CONTEXT=${CONTEXT:-GlacierJournalism}
INTERACTIVE=${INTERACTIVE:-false}
WITH_BROWSER=${BROWSER:-true}
WITH_LOGS=${LOGS:-true}
DATA_DIR=${DATA_DIR:-$SYSTEM_DIR/../data}
RESULTS_DIR=${RESULTS_DIR:-$SYSTEM_DIR/../results}

if [ "$WITH_BROWSER" != "true" ] && [ "$WITH_LOGS" != "true" ]; then
  echo "Error: at least one of BROWSER=true or LOGS=true must be set" >&2
  exit 1
fi

TIMESTAMP=$(date +%d%m%y_%H%M)
BROWSER_SUFFIX=$([ "$WITH_BROWSER" = "true" ] && echo "_browser" || echo "")
LOGS_SUFFIX=$([ "$WITH_LOGS" = "true" ] && echo "_logs" || echo "")
RESULT_DIR="$RESULTS_DIR/$CONTEXT/stage1${BROWSER_SUFFIX}${LOGS_SUFFIX}_${TIMESTAMP}"

KEYS='.exploration_task + " " + .[$ctx].task + "\n\n"'
[ "$WITH_BROWSER" = "true" ] && KEYS+=' + .exploration_browser_hint + " " + .[$ctx].url + "\n\n"'
[ "$WITH_LOGS" = "true" ] && KEYS+=' + .exploration_logs_hint + " " + .[$ctx].log_file + "\n\n"'
KEYS+=' + .exploration_output'

PROMPT="$(jq -r --arg ctx "$CONTEXT" "$KEYS" "$PROMPTS")"
CHROME_FLAG=$( [ "$WITH_BROWSER" = "true" ] && echo "--chrome" || echo "" )
LOGFILE="$(jq -r --arg ctx "$CONTEXT" '.[$ctx].log_file' "$PROMPTS")"
OUTPUT_FILES=(learning_process.md)

echo "$CONTEXT"
echo "$PROMPT"
[ "$WITH_LOGS" = "true" ] && echo "Logs: $DATA_DIR/$LOGFILE"

source "$SYSTEM_DIR/common.sh"
