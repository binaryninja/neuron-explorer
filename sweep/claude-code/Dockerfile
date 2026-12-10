FROM node:22-bookworm-slim
ARG CLAUDE_CODE_VERSION
RUN test -n "$CLAUDE_CODE_VERSION" && apt-get update && apt-get install -y --no-install-recommends bash ca-certificates curl git ripgrep python3 && rm -rf /var/lib/apt/lists/* && npm install -g @anthropic-ai/claude-code@"$CLAUDE_CODE_VERSION" && claude --version
USER node
WORKDIR /workspace/repo
ENV CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_AUTOUPDATER=1 DISABLE_TELEMETRY=1 DISABLE_ERROR_REPORTING=1
ENTRYPOINT ["claude"]
