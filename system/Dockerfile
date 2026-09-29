FROM node:22-slim

RUN set -eux; \
    apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        sudo \
        python3 python3-pip python3-venv

# Claude Code (version used in the paper)
RUN npm install -g @anthropic-ai/claude-code@2.1.228

RUN useradd -m claude && \
    echo "claude ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/claude

ENV USER_HOME=/home/claude
WORKDIR /home/claude

USER claude

RUN python3 -m venv .venv
ENV PATH="/home/claude/.venv/bin:$PATH"
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Claude Code settings, first-run state, and the claude.ai login created by
# login.sh (claude/.credentials.json, git-ignored; see README)
COPY --chown=claude:claude claude/ .claude/
RUN mv .claude/claude.json .claude.json
