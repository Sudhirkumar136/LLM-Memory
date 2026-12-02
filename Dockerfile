# Local memory for Claude Code and Codex, packaged as a container.
# No third-party packages: the image is Python plus this repository.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LOCAL_MEMORY_DB=/data/memory.sqlite3

WORKDIR /app
COPY memory.py ./
COPY local_memory ./local_memory
COPY examples ./examples
COPY tests ./tests

# Keep the database in a volume so it survives container restarts.
RUN mkdir -m 700 /data
VOLUME ["/data"]

ENTRYPOINT ["python", "/app/memory.py"]
CMD ["--help"]
