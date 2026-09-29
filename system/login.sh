#!/usr/bin/env bash
# One-time: sign Claude Code in with a claude.ai account and store the login in
# claude/.credentials.json (git-ignored), which the Dockerfile copies into the image.
set -e

SYSTEM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONTAINER=discoagent-login

docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker build -t discoagent "$SYSTEM_DIR"
docker run -d --name "$CONTAINER" discoagent sleep infinity
docker exec -it "$CONTAINER" claude --chrome /login
docker cp "$CONTAINER:/home/claude/.claude/.credentials.json" "$SYSTEM_DIR/claude/.credentials.json"
docker rm -f "$CONTAINER" >/dev/null

echo "Saved login to $SYSTEM_DIR/claude/.credentials.json"
