#!/usr/bin/env bash
# Sourced by run_stage*.sh after setting stage-specific vars:
#   RESULT_DIR, PROMPT, LOGFILE, CHROME_FLAG, OUTPUT_FILES (array), CONTEXT_DOC (optional)
# Reads from environment: CONTEXT, WITH_BROWSER, WITH_LOGS, INTERACTIVE, MODEL, DATA_DIR

mkdir -p "$RESULT_DIR"
echo "Result dir: $RESULT_DIR"

MODEL=${MODEL:-claude-opus-4-8}

jq -n \
  --arg context "$CONTEXT" \
  --arg browser "$WITH_BROWSER" \
  --arg logs "$WITH_LOGS" \
  --arg prompt "$PROMPT" \
  --arg logfile "$LOGFILE" \
  --arg model "$MODEL" \
  --arg context_doc "${CONTEXT_DOC:-}" \
  '{context: $context, browser: $browser, logs: $logs, prompt: $prompt, logfile: $logfile, model: $model}
   + (if $context_doc != "" then {context_doc: $context_doc} else {} end)' \
  > "$RESULT_DIR/config.json"

CONTAINER=discoagent
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

RUN_OPTS=(--name "$CONTAINER")
[ "$WITH_LOGS" = "true" ] && RUN_OPTS+=(-v "$DATA_DIR/$LOGFILE:/home/claude/$LOGFILE:ro")
[ -n "${CONTEXT_DOC:-}" ] && RUN_OPTS+=(-v "$CONTEXT_DOC:/home/claude/learning_process.md:ro")

CLAUDE_CMD="claude --model $MODEL $CHROME_FLAG --permission-mode bypassPermissions"

docker build -t discoagent "$SYSTEM_DIR"

if [ "$INTERACTIVE" = "true" ]; then
  docker run -d "${RUN_OPTS[@]}" discoagent sleep infinity
  docker exec -it "$CONTAINER" $CLAUDE_CMD "$PROMPT"
else
  docker run "${RUN_OPTS[@]}" -e "CLAUDE_PROMPT=$PROMPT" \
    discoagent sh -c "$CLAUDE_CMD \"\$CLAUDE_PROMPT\""
fi

# Collect the stage's artifacts and the agent's session transcript
for f in "${OUTPUT_FILES[@]}"; do
  docker cp "$CONTAINER:/home/claude/$f" "$RESULT_DIR/" 2>/dev/null || echo "[warn] $f not produced"
done
docker cp "$CONTAINER:/home/claude/.claude/projects/-home-claude/." "$RESULT_DIR/"

docker rm -f "$CONTAINER" >/dev/null
