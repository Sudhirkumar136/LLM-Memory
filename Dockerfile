# Local memory for Claude Code and Codex.
# Python and SQLite come from the official python image; Ollama runs in its own
# container (see compose.yaml). No third-party Python packages are installed.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LOCAL_MEMORY_DB=/data/memory.sqlite3 \
    MEMORY_OLLAMA=1

# Fail the build early if this image's SQLite lacks the FTS5 full-text index.
RUN python -c "import sqlite3; sqlite3.connect(':memory:').execute('create virtual table t using fts5(x)'); print('SQLite', sqlite3.sqlite_version, 'with FTS5')"

WORKDIR /app
COPY memory.py ./
COPY local_memory ./local_memory
COPY docker ./docker
COPY examples ./examples
COPY tests ./tests

# `llm-memory` on PATH: supervise watchers by default, or run any engine command.
RUN mkdir -m 700 /data \
 && printf '#!/bin/sh\nexec python /app/docker/entrypoint.py "$@"\n' > /usr/local/bin/llm-memory \
 && chmod 755 /usr/local/bin/llm-memory
VOLUME ["/data"]

# Healthy while every watcher is running (the supervisor refreshes a heartbeat file).
HEALTHCHECK --interval=15s --timeout=5s --start-period=2m --retries=3 \
  CMD python /app/docker/entrypoint.py health

ENTRYPOINT ["llm-memory"]
