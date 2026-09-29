#!/usr/bin/env bash
# Context understanding (RQ1): answer all questions of a context in one pass -> answers.csv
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
# Leave unset to answer without context documentation.
STAGE1_DIR=${STAGE1_DIR:-}
CONTEXT_DOC=""
if [ -n "$STAGE1_DIR" ]; then
  CONTEXT_DOC="$(cd "$STAGE1_DIR" && pwd)/learning_process.md"
  [ -f "$CONTEXT_DOC" ] || { echo "Error: $CONTEXT_DOC not found" >&2; exit 1; }
fi

if [ -z "$CONTEXT_DOC" ] && [ "$WITH_BROWSER" != "true" ] && [ "$WITH_LOGS" != "true" ]; then
  echo "Error: set STAGE1_DIR, BROWSER=true, or LOGS=true" >&2
  exit 1
fi

# Question categories: all of the context's, or only RUBRIC if set
if [ -n "$RUBRIC" ]; then
  RUBRICS=("$RUBRIC")
else
  RUBRICS=()
  while IFS= read -r line; do
    RUBRICS+=("$line")
  done < <(jq -r --arg ctx "$CONTEXT" '.[$ctx].questions | keys[]' "$PROMPTS")
  if [ "${#RUBRICS[@]}" -eq 0 ]; then
    echo "Error: no questions found for CONTEXT=$CONTEXT" >&2
    exit 1
  fi
fi

# Build a single block listing every (rubric, question) pair. Reference answers are not included.
QUESTIONS_BLOCK=""
TOTAL=0
for rubric in "${RUBRICS[@]}"; do
  NUM_QUESTIONS=$(jq -r --arg ctx "$CONTEXT" --arg rubric "$rubric" \
    '.[$ctx].questions[$rubric] | length' "$PROMPTS")
  if [ "$NUM_QUESTIONS" = "null" ] || [ "$NUM_QUESTIONS" = "0" ]; then
    echo "Error: no questions found for CONTEXT=$CONTEXT RUBRIC=$rubric" >&2
    exit 1
  fi
  for i in $(seq 1 "$NUM_QUESTIONS"); do
    Q_TEXT="$(jq -r --arg ctx "$CONTEXT" --arg rubric "$rubric" --argjson idx "$((i - 1))" \
      '.[$ctx].questions[$rubric][$idx].question' "$PROMPTS")"
    QUESTIONS_BLOCK+="- [${rubric} #${i}] ${Q_TEXT}"$'\n'
    TOTAL=$((TOTAL + 1))
  done
done

echo "Total questions: $TOTAL across rubrics: ${RUBRICS[*]}"

TIMESTAMP=$(date +%d%m%y_%H%M)
# e.g. qa/doc_browser_logs_<ts>, or qa/scaffolds_doc_<ts> when RUBRIC is set
NAME=()
[ -n "$RUBRIC" ] && NAME+=("$RUBRIC")
[ -n "$CONTEXT_DOC" ] && NAME+=(doc)
[ "$WITH_BROWSER" = "true" ] && NAME+=(browser)
[ "$WITH_LOGS" = "true" ] && NAME+=(logs)
NAME+=("$TIMESTAMP")
RESULT_DIR="$RESULTS_DIR/$CONTEXT/qa/$(IFS=_; echo "${NAME[*]}")"

TAIL_KEYS='""'
[ -n "$CONTEXT_DOC" ] && TAIL_KEYS+=' + .exploration_hint + "\n\n"'
[ "$WITH_BROWSER" = "true" ] && TAIL_KEYS+=' + .browser_hint + " " + .[$ctx].url + "\n\n"'
[ "$WITH_LOGS" = "true" ] && TAIL_KEYS+=' + .log_hint + " " + .[$ctx].log_file + "\n\n"'

MULTI_TASK="$(jq -r --arg total "$TOTAL" '.multi_question_task | gsub("\\{TOTAL\\}"; $total)' "$PROMPTS")"
MULTI_OUTPUT="$(jq -r --arg total "$TOTAL" '.multi_question_output | gsub("\\{TOTAL\\}"; $total)' "$PROMPTS")"
TAIL_PROMPT="$(jq -r --arg ctx "$CONTEXT" "$TAIL_KEYS" "$PROMPTS")"

PROMPT="${MULTI_TASK}${QUESTIONS_BLOCK}
${MULTI_OUTPUT}

${TAIL_PROMPT}"

CHROME_FLAG=$( [ "$WITH_BROWSER" = "true" ] && echo "--chrome" || echo "" )
LOGFILE="$(jq -r --arg ctx "$CONTEXT" '.[$ctx].log_file' "$PROMPTS")"
OUTPUT_FILES=(answers.csv)

echo "$CONTEXT"
echo "$PROMPT"
[ "$WITH_LOGS" = "true" ] && echo "Logs: $DATA_DIR/$LOGFILE"
[ -n "$CONTEXT_DOC" ] && echo "Context documentation: $CONTEXT_DOC"

source "$SYSTEM_DIR/common.sh"
