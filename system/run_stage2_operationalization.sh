#!/usr/bin/env bash
# Stage 2: Theory Operationalization -> indicators.csv, implementation.py
set -e

SYSTEM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROMPTS="$SYSTEM_DIR/prompts.json"

CONTEXT=${CONTEXT:-GlacierJournalism}
INTERACTIVE=${INTERACTIVE:-false}
WITH_BROWSER=${BROWSER:-true}
WITH_LOGS=${LOGS:-true}
DATA_DIR=${DATA_DIR:-$SYSTEM_DIR/../data}
RESULTS_DIR=${RESULTS_DIR:-$SYSTEM_DIR/../results}

# Optional: a Stage 1 result directory; its learning_process.md is given to the agent.
# Leave unset to run Stage 2 without context documentation.
STAGE1_DIR=${STAGE1_DIR:-}
CONTEXT_DOC=""
if [ -n "$STAGE1_DIR" ]; then
  CONTEXT_DOC="$(cd "$STAGE1_DIR" && pwd)/learning_process.md"
  [ -f "$CONTEXT_DOC" ] || { echo "Error: $CONTEXT_DOC not found" >&2; exit 1; }
fi

TIMESTAMP=$(date +%d%m%y_%H%M)
DOC_SUFFIX=$([ -n "$CONTEXT_DOC" ] && echo "_doc" || echo "")
BROWSER_SUFFIX=$([ "$WITH_BROWSER" = "true" ] && echo "_browser" || echo "")
LOGS_SUFFIX=$([ "$WITH_LOGS" = "true" ] && echo "_logs" || echo "")
RESULT_DIR="$RESULTS_DIR/$CONTEXT/stage2${DOC_SUFFIX}${BROWSER_SUFFIX}${LOGS_SUFFIX}_${TIMESTAMP}"

KEYS='.indicator_task + " " + .[$ctx].theoretical_constructs + "\n\n The learner task was: " + .[$ctx].task + "\n\n"'
[ -n "$CONTEXT_DOC" ] && KEYS+=' + .exploration_hint + "\n\n"'
[ "$WITH_BROWSER" = "true" ] && KEYS+=' + .browser_hint + " " + .[$ctx].url + "\n\n"'
[ "$WITH_LOGS" = "true" ] && KEYS+=' + .log_hint + " " + .[$ctx].log_file + "\n\n"'

PROMPT="$(jq -r --arg ctx "$CONTEXT" "$KEYS" "$PROMPTS")"
CHROME_FLAG=$( [ "$WITH_BROWSER" = "true" ] && echo "--chrome" || echo "" )
LOGFILE="$(jq -r --arg ctx "$CONTEXT" '.[$ctx].log_file' "$PROMPTS")"
OUTPUT_FILES=(indicators.csv implementation.py)

echo "$CONTEXT"
echo "$PROMPT"
[ "$WITH_LOGS" = "true" ] && echo "Logs: $DATA_DIR/$LOGFILE"
[ -n "$CONTEXT_DOC" ] && echo "Context documentation: $CONTEXT_DOC"

source "$SYSTEM_DIR/common.sh"
