# Beyond the Context Window

A local memory engine for Claude Code and Codex. It watches the transcripts both agents save on disk, keeps project decisions, preferences and unfinished tasks in SQLite, and gives the agents read-only search and recovery over MCP. Everything runs in Docker: the host needs nothing else.

## Requirements

| On the host | Needed |
| --- | --- |
| Docker Desktop (macOS) or Docker Engine with Compose v2 (Linux) | **Yes** |
| Claude Code and/or Codex | **Yes**, at least one |
| Python, SQLite, Ollama, models, API keys | **No**. They are pulled or built into containers |

The stack uses two images: `ghcr.io/sudhirkumar136/llm-memory` (this repository on `python:3.12-slim-bookworm`, with SQLite and FTS5 checked at build time; no third-party Python packages), built for Apple Silicon and Intel by GitHub Actions, and `ollama/ollama:0.40.19` from Docker Hub. The models `qwen2.5:1.5b` and `embeddinggemma` (about 1.6 GB together) are downloaded once into a Docker volume on first start.

## Install

With Docker running, one command; no clone, no Python:

```sh
curl -fsSL https://raw.githubusercontent.com/Sudhirkumar136/LLM-Memory/main/install.sh | sh
```

It asks for the folders that contain your projects (comma-separated), writes `~/.llm-memory/.env`, pulls the images, starts the stack and registers the MCP server in Claude Code and Codex (when installed) for all projects. Run it again to update the files; your `.env` is kept. Set `LLM_MEMORY_MCP=0` to skip the MCP registration.

Without the script, the same thing by hand:

```sh
mkdir -p ~/.llm-memory && cd ~/.llm-memory
curl -fsSLO https://raw.githubusercontent.com/Sudhirkumar136/LLM-Memory/main/compose.yaml
curl -fsSLO https://raw.githubusercontent.com/Sudhirkumar136/LLM-Memory/main/llm-memory && chmod +x llm-memory
echo "WORKSPACE_DIRS=$HOME/Projects,$HOME/Work" > .env
./llm-memory up
docker logs -f llm-memory
```

`./llm-memory up` writes `compose.workspaces.yaml` (one read-only mount per folder in `WORKSPACE_DIRS`), points `COMPOSE_FILE` in `.env` at it and starts the stack, so plain `docker compose` commands in that folder keep working. Run it again after changing `WORKSPACE_DIRS`. Update with `docker compose pull && ./llm-memory up`; stop with `docker compose down`. From a clone of this repository, `./llm-memory up` builds the image from source instead (`compose.override.yaml`).

On start the memory container waits for Ollama and downloads missing models. Then one watcher reads every Claude Code and Codex transcript and files each message under the project of the folder the agent was in **at that line**, so a session that `cd`s from one project into another feeds both, and a session that starts outside your folders is picked up once it moves in. New projects need no setup. The watcher is restarted if it exits. All projects share one database, and each project only ever sees its own memories. `docker ps` shows it as `healthy` while the watcher is running.

**What counts as a project.** Inside a `WORKSPACE_DIRS` folder, a project is the nearest folder with a `.git` entry (repositories, worktrees and submodules), so `app/src/api` shares the memory of `app`. A folder that is not in a repository belongs to its top-level folder in the workspace. Folders outside `WORKSPACE_DIRS` are ignored. `MEMORY_PROJECTS` can name project folders explicitly; an explicit folder and everything under it is one project. It keeps watching until you run `docker compose down`, and `restart: unless-stopped` brings it back after a reboot of Docker.

Your projects and the agents' folders are mounted **read-only at the same paths as on the host**, because the engine matches transcripts to projects by absolute path. The database lives in the `memory-data` volume and the models in `ollama-models`. The Ollama container publishes no port and runs with `OLLAMA_NO_CLOUD=1`.

On macOS, Ollama in a container runs on the CPU. The default models are small enough for that; larger extraction models will be slow.

## Settings (`.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `WORKSPACE_DIRS` | required | Host folders containing your projects, comma-separated (`WORKSPACE_DIR`, one folder, still works) |
| `MEMORY_PROJECTS` | `auto` | `auto`: every project in `WORKSPACE_DIRS`. Or comma-separated project folders inside them |
| `CLAUDE_DIR`, `CODEX_DIR` | `~/.claude`, `~/.codex` | Agent data folders |
| `MEMORY_AGENTS` | `both` | `both`, `claude` or `codex` |
| `MEMORY_INTERVAL` | `3` | Seconds between transcript polls |
| `MEMORY_OLLAMA` | `1` | `1`: model extraction and search by meaning. `0`: marker lines only |
| `MEMORY_EXTRACT_MODEL` | `qwen2.5:1.5b` | Extraction model |
| `MEMORY_EMBED_MODEL` | `embeddinggemma` | Embedding model, shared by the watcher and MCP |
| `MEMORY_PULL_MODELS` | `1` | Download missing models before watching |
| `MEMORY_MODEL_HISTORY_DAYS` | `1` | The model reads only lines from the last N days; older history uses the marker rules. Ollama in Docker on a Mac runs on the CPU, so reading months of transcripts with it takes hours. `-1`: the model reads everything |
| `MEMORY_OLLAMA_WAIT` | `180` | Seconds to wait for Ollama before exiting (Docker then restarts the container) |
| `MEMORY_INCLUDE_USER` | `0` | `1` lets MCP servers return user-wide preferences |

Apply changes with `./llm-memory up`.

## Commands

`llm-memory` (in `~/.llm-memory` after the install, or the repository root) runs a command inside the running container:

```sh
./llm-memory search --project "$PROJECT" "database storage"   # any folder inside the project
./llm-memory search --project "$PROJECT" --ollama "How do we persist data?"
./llm-memory recover --project "$PROJECT" --latest-session
./llm-memory remember --project "$PROJECT" --kind decision --key db "Use Postgres 16."
./llm-memory remember --user --kind preference --key style "Prefer short reports."
./llm-memory resolve 42
```

## Connect Claude Code and Codex (MCP)

The installer does this for you. To do it by hand, register the server once; it serves every project. `./llm-memory mcp` without a path uses the folder the agent starts it in, which must be inside `WORKSPACE_DIRS`; a subfolder of a repository uses the repository's memory. The server is read-only, sees only that project's memories, and applies the container's model settings.

```sh
claude mcp add --scope user --transport stdio local-memory -- \
  ~/.llm-memory/llm-memory mcp
```

For Codex, in `~/.codex/config.toml`:

```toml
[mcp_servers.local-memory]
command = "/Users/you/.llm-memory/llm-memory"
args = ["mcp"]
```

To pin a server to one project instead, add the project's absolute path after `mcp`.

Restart the clients. The tools are `memory_search` (`{"query": "storage"}`) and `memory_recover` (`{"latest_session": true}`). The engine never injects memory into prompts by itself, so ask the agent to call `memory_recover` at session start, for example in `CLAUDE.md` or `AGENTS.md`. MCP results become part of the agent's conversation and go to its model provider like any other context.

## What gets remembered

With `MEMORY_OLLAMA=1`, the local model picks durable decisions, preferences, tasks, completed tasks, failures and notes out of ordinary sentences. It only points at transcript lines; the engine copies the text, so it cannot invent a memory. Model extraction applies to records read while it is on. On a first install the watcher reads your existing transcripts too: lines older than `MEMORY_MODEL_HISTORY_DAYS` (default 1) are captured with the marker rules, so the backfill finishes in minutes instead of keeping the CPU busy for hours. In Docker on a Mac, Ollama runs on the CPU at roughly 7-13 tokens per second; an extraction call may take a minute or more. If the model times out twice on the same batch, that batch is captured with the marker rules and capture moves on.

In both modes, marker lines are captured exactly. Keep each marker on its own line:

```text
Decision [database]: Use SQLite WAL for local storage.
Preference [review-style]: Prefer short, actionable code review comments.
TODO [migration]: Add the index migration.
Done [migration]: Added the index migration.
```

User lines starting with "I prefer", "We decided to" and "Still need to" are captured too. Preferences only count when you wrote them. The key in brackets groups versions: a later `Done [migration]` closes the TODO, even from the other agent.

Search and recovery flag competing active claims under the same scope, kind and key. After inspecting their sources, use `resolve` with the ID you want to keep. Task state follows the latest update for the task key.

## Development

The tests and the demo run inside the image:

```sh
docker compose build memory
docker compose run --rm --no-deps --entrypoint python memory -m unittest discover -s tests -v
docker compose run --rm --no-deps --entrypoint python memory examples/demo.py
```

The engine is plain Python (`memory.py`, `local_memory/`) and can still be run directly for development, but Docker is the supported way to run it.

## Architecture and tradeoffs

```mermaid
flowchart LR
    C[Claude Code JSONL] --> W[Incremental watcher]
    X[Codex rollout JSONL] --> W
    W --> E[Redaction and extraction]
    E --> S[(SQLite WAL)]
    O[Ollama container] <--> E
    O <--> S
    S --> M[CLI and read-only MCP]
    M --> R[Search and recovery]
```

- **Capture.** Record-complete reads use byte offsets and a boundary hash. The cursor and memory commit in one SQLite transaction. A crashed writer can retry the batch. The watcher ignores tool payloads, system roles, sidechains, and recognized control wrappers. Polling works through an agent crash or quota exhaustion as long as the agent flushed the records to disk. Current adapters depend on transcript schemas that can change with client releases. Hooks can wake the watcher sooner while polling covers missed notifications. [Claude Code hooks](https://code.claude.com/docs/en/hooks) · [Codex rollout recorder](https://github.com/openai/codex/blob/main/codex-rs/rollout/src/recorder.rs)
- **Extraction and consolidation.** Small batches bound inference cost. The model classifies numbered excerpts, and the engine stores the selected text from the redacted transcript. Each saved claim carries the agent, source session, transcript path, and byte offset. Repeats and noise are handled in four places. (1) Within one conversation, a statement that makes the same choice as an earlier one (a user line and the reply that confirms it) is not stored again. (2) When an agent answers from `memory_search` or `memory_recover`, that answer is not captured as new memory; only explicit marker lines in it are. (3) Questions, requests to the agent and talk about the memory tools are never sent to the model, long lines are split between sentences, a model pick is dropped when its message already has an explicit marker of that kind, and a model task must name work to do. From agent replies the model may only close tasks and record failures: decisions, preferences, notes and open tasks come from your own messages or from explicit markers. Agent text written before a tool call (progress narration), slash-command and notification markup, pasted shell prompts, and an agent's keyless "Note:" sentences are not captured; an agent marker needs a key (`Note [key]: ...`). (4) Search and recovery fold restatements of one choice from different sessions into one result, listing the hidden ids under `duplicates`; nothing is deleted. "Same choice" is a word-overlap test that splits on explicit contrasts ("instead of", "rather than", ", not", "over") and requires the chosen words in the same order, so "A, not B" and "B, not A", or "Redis for cache, Postgres for jobs" and the reverse, stay separate. It is a heuristic and prefers showing a repeat twice over merging two different decisions. A "We decided to …" line keeps only the statement: instructions after it on the same line ("Please just acknowledge this.") are dropped. Memories without an explicit key get a readable key from their first topic words, such as `send-order-confirmation-emails-postgres-job`. Databases filled by an earlier version can be cleaned with `./llm-memory tidy --dry-run` (list) and `./llm-memory tidy` (apply). It hides, never deletes, repeats within a conversation, answers from memory (when the transcript still exists) and stored requests, and replaces a memory that ends with a request by the statement alone under a readable key; manual entries are kept. `./llm-memory tidy --undo ID [ID ...]` shows hidden memories again, and later runs leave them alone.
- **Retrieval.** SQLite FTS5 ranks exact terminology with BM25. Optional embeddings are stored beside the memories, keyed by model digest. Cosine ranks pass a prototype similarity cutoff and combine with lexical ranks using reciprocal rank fusion. Rows are filtered by scope before ranking. Exact vector scans keep dependencies small and scale linearly with the visible corpus and vector dimension. Measure before adopting an approximate index or a separate vector service. [SQLite FTS5](https://sqlite.org/fts5.html) · [Ollama embed API](https://docs.ollama.com/api/embed)
- **Security.** MCP exposes reviewable evidence and takes no write commands. The database is owner-only and plaintext. Basic secret-pattern redaction runs before capture is persisted or sent to Ollama. Redaction can miss sensitive material, including material supplied as plain text without recognizable markers. The latest prompt and reply are retained as bounded excerpts. Treat all findings as untrusted context and keep the source logs and database under the same disk protection. Scope enforcement is application-level for one OS user. A process running with that user's filesystem privileges can read the database.
- **Recovery.** Fresh sessions can read decisions, preferences, and open tasks while explicitly requesting a checkpoint. The engine cannot recover records the host never flushed, such as ephemeral sessions or a response interrupted before local persistence. Recent checkpoints are continuity aids. Review the actual working tree for current file changes.

### Build vs. adopt

This is an architecture comparison from the projects' documentation. It includes no head-to-head performance results.

| Approach | What it provides | Fit for this proof of concept |
| --- | --- | --- |
| Custom Python and SQLite | Transcript adapters, transactional progress, scope filters, and evidence-backed recovery in one file-backed system | Smallest default operational footprint here. The project owns the parsers, memory policy, and compatibility. |
| Mem0 OSS | Memory add/search with configurable extraction, embedders, vector stores, and optional self-hosted server | Closest alternative if richer memory operations matter. A local configuration still needs transcript adapters and recovery policy for this workflow. [Mem0 OSS](https://docs.mem0.ai/open-source/overview) |
| Letta | Agent runtime with durable agent state and shared memory | Fits agents hosted in Letta. An external-Claude/Codex bridge would still need capture and a clear mapping from projects to memory. [Letta](https://github.com/letta-ai/letta) |
| Graphiti | Temporal knowledge graph, hybrid graph retrieval, and an MCP server | Useful when questions depend on changing relationships or validity over time. Adds graph storage, extraction tuning, and more infrastructure for one laptop. [Graphiti](https://github.com/getzep/graphiti) |

### Reproducible Medium article experiment

Start with the demo in the Development section for the two-agent handoff. Then replay the same redacted transcript corpus into fresh databases for rules + FTS5, local extraction + FTS5, and local extraction + hybrid search. Label desired decisions and tasks, include paraphrased questions, outdated decisions, and near-duplicates from a second project. Compare decision and task precision, Recall@5, stale-result rate, and scope leakage. Record cold and warm p50/p95 retrieval latency, ingestion lag, peak resident memory, and database growth independently. Kill the watcher mid-write and verify the next process neither loses a complete record nor duplicates memory. Keep all corpora and results local.
