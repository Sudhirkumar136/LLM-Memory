# Beyond the Context Window

A local memory engine for Claude Code and Codex. It watches saved transcripts, keeps project decisions and unfinished tasks in SQLite, and exposes read-only search and recovery over MCP stdio. Python and SQLite FTS5 are enough to run the default mode offline. Optional Ollama models add broader extraction and semantic search on the same machine.

## Run on this Mac

From this directory, use Python 3.10 or newer with SQLite FTS5 support.

```sh
python3 examples/demo.py
python3 -m unittest discover -s tests -v
```

The demo uses synthetic transcripts and a temporary database. It recovers a decision and an unfinished task from Claude Code, then observes Codex completing that task.

Choose a project to monitor. Use the same absolute project directory in the watcher, CLI, and both MCP clients.

```sh
ENGINE="$PWD/memory.py"
PYTHON="$(python3 -c 'import sys; print(sys.executable)')"
PROJECT="/absolute/path/to/your/project"

"$PYTHON" "$ENGINE" watch --project "$PROJECT"
```

The foreground watcher polls every three seconds. It reads existing completed records on first use and tails new records as they arrive. Pass `--once` to catch up and exit, `--agent claude` or `--agent codex` to enable one adapter, or use `--claude-root` and `--codex-root` for custom transcript paths. Defaults are `$CLAUDE_CONFIG_DIR/projects` or `~/.claude/projects`, and `$CODEX_HOME/sessions` or `~/.codex/sessions`. The transcript's initial working directory must resolve to the selected project path. A checkout in a different location has its own project scope.

In another terminal, set the same variables and run:

```sh
"$PYTHON" "$ENGINE" search --project "$PROJECT" "database storage"
"$PYTHON" "$ENGINE" recover --project "$PROJECT" --latest-session
```

The default database is `.local-memory/memory.sqlite3` alongside this README. Set `LOCAL_MEMORY_DB` or give every process the same leading `--db /private/path/memory.sqlite3` option to use another location. Keep its directory private and outside synced folders.

## Share through MCP

Once the watcher is running, register a project-pinned stdio server. For Claude Code, use local scope from the target project:

```sh
cd "$PROJECT"
claude mcp add --scope local --transport stdio local-memory -- \
  "$PYTHON" "$ENGINE" mcp --project "$PROJECT"
```

For Codex, add the following to the trusted project's `.codex/config.toml`. Use the same absolute paths you used for Claude Code:

```toml
[mcp_servers.local-memory]
command = "/absolute/path/to/python3"
args = ["/absolute/path/to/LLM-Memory/memory.py", "mcp",
        "--project", "/absolute/path/to/your/project"]
```

Restart the clients after configuring. Call `memory_search` with `{"query":"storage"}` or `memory_recover` with `{"latest_session":true}`. Named sessions use an agent-prefixed ID such as `claude:session-id`. The MCP client cannot choose a different project through tool arguments. Add `--include-user` to a server configuration if that client should read shared user-level preferences. [Claude Code MCP](https://code.claude.com/docs/en/mcp) · [Codex MCP](https://developers.openai.com/codex/mcp) · [MCP stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)

The memory engine and CLI work offline. A cloud-backed agent can send returned MCP content to its own model provider as conversation context. For an entirely offline workflow, use the CLI or a locally hosted model and MCP client. The engine never automatically injects retrieved memory into an agent's prompts.

## What gets remembered

The built-in extractor recognizes user statements starting with “I prefer”, “We decided to”, and “Still need to”. Stable keys let the engine group competing versions, track completion across agents, and deduplicate repeated claims. For example, these transcript lines need no local LLM:

```text
Decision [database]: Use SQLite WAL for local storage.
Preference [review-style]: Prefer short, actionable code review comments.
TODO [migration]: Add the index migration.
Done [migration]: Added the index migration.
```

Keep each marker on its own line. Project memories are available across agents. Session checkpoints are private by default to the normal recovery view. Request the named session or explicitly select the latest session within the configured project. Shared user preferences are always explicit. Examples:

```sh
"$PYTHON" "$ENGINE" remember --user --kind preference --key style "Prefer short reports."
"$PYTHON" "$ENGINE" recover --project "$PROJECT" --include-user
"$PYTHON" "$ENGINE" remember --project "$PROJECT" --kind task --key migration --done "Migration completed."
"$PYTHON" "$ENGINE" resolve 42
```

Search and recovery flag competing active claims under the same scope, kind, and key. After inspecting their provenance, use `resolve` with the ID you want to keep. Superseded variants stay out of retrieval, including when the same text is replayed. Task state uses the latest timestamped update for the task key. To store a session-only note, add `--session agent:session-id` to `remember`.

## Run with Ollama

Install Ollama for macOS. If the Ollama menu-bar app is running, quit it before starting the server below so that the new process can bind to the same port. Run these commands in macOS Terminal. The weights need a one-time download. After that, capture and retrieval use the loopback server without an API key. [Ollama macOS installation](https://docs.ollama.com/macos)

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

In another terminal, from this repository:

```sh
ollama pull qwen2.5:1.5b
ollama pull embeddinggemma

python3 examples/demo.py --ollama
```

The demo uses synthetic transcripts and a temporary database. It checks that Ollama extracts an unmarked decision and that the embedding index finds it using a query that FTS5 alone does not match.

Once the demo passes, monitor the chosen project:

```sh
"$PYTHON" "$ENGINE" watch --project "$PROJECT" --ollama
```

In another terminal with the same variables:

```sh
"$PYTHON" "$ENGINE" search --project "$PROJECT" --ollama "How do we persist data?"
"$PYTHON" "$ENGINE" recover --project "$PROJECT" --latest-session
```

Add `--ollama` to each MCP command for hybrid retrieval. Override model tags with `--extract-model` on the watcher and `--embed-model` on the watcher and clients. Use the same embedding model across those processes. The extractor can retain failures with stated causes and close tasks when a grounded completion uses the same task key. For explicit completion, use `Done [task-key]: …`.

If the query model is unavailable, retrieval falls back to FTS5. If the extraction model is unavailable, the watcher keeps its cursor at the failed batch and retries. Restart in the default rules-only mode to process the backlog without Ollama. Semantic indexing backfills stored memories when enabled. Model-based extraction applies to records ingested while it is enabled. To extract from the beginning of historical transcripts without changing your existing store, pass a separate leading `--db` path to the watcher, CLI, and MCP clients. [Ollama local-only mode](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features) · [Qwen2.5 1.5B](https://ollama.com/library/qwen2.5:1.5b) · [EmbeddingGemma](https://ollama.com/library/embeddinggemma)

## Run with Docker

The image is Python 3.12 plus this repository, with no other packages. Build it and check it:

```sh
docker build -t llm-memory .
docker run --rm --entrypoint python llm-memory examples/demo.py
```

Mount the transcript folders read-only, mount the project at the **same absolute path** it has on the host (the engine matches transcripts by that path), and keep the database in a private host folder:

```sh
mkdir -m 700 -p ~/.llm-memory
PROJECT="/absolute/path/to/your/project"
docker run --rm -i \
  -v ~/.claude:"$HOME/.claude":ro -v ~/.codex:"$HOME/.codex":ro \
  -v "$PROJECT":"$PROJECT" -v ~/.llm-memory:/data \
  llm-memory watch --project "$PROJECT" \
  --claude-root "$HOME/.claude/projects" --codex-root "$HOME/.codex/sessions"
```

Use the same `docker run -i … llm-memory mcp --project "$PROJECT"` command (with the project and `/data` mounts) as the MCP server command in Claude Code or Codex. For Ollama mode, run Ollama on the host and add `-e OLLAMA_HOST=host.docker.internal:11434` to each container, plus `--ollama`.

Outside Docker, `OLLAMA_HOST` is optional and defaults to `127.0.0.1:11434`.

## Architecture and tradeoffs

```mermaid
flowchart LR
    C[Claude Code JSONL] --> W[Incremental watcher]
    X[Codex rollout JSONL] --> W
    W --> E[Redaction and extraction]
    E --> S[(SQLite WAL)]
    O[Optional loopback Ollama] <--> E
    O <--> S
    S --> M[CLI and read-only MCP]
    M --> R[Search and recovery]
```

- **Capture.** Record-complete reads use byte offsets and a boundary hash. The cursor and memory commit in one SQLite transaction. A crashed writer can retry the batch. The watcher ignores tool payloads, system roles, sidechains, and recognized control wrappers. Polling works through an agent crash or quota exhaustion as long as the agent flushed the records to disk. Current adapters depend on transcript schemas that can change with client releases. Hooks can wake the watcher sooner while polling covers missed notifications. [Claude Code hooks](https://code.claude.com/docs/en/hooks) · [Codex rollout recorder](https://github.com/openai/codex/blob/main/codex-rs/rollout/src/recorder.rs)
- **Extraction and consolidation.** Small batches bound inference cost. The model classifies numbered excerpts, and the engine stores the selected text from the redacted transcript. Each saved claim carries the agent, source session, transcript path, and byte offset. Normalized exact deduplication is predictable. Paraphrase consolidation and contradictions under different keys are open problems. A useful next experiment is similarity-based merge *suggestions* with evidence, evaluated against pairs of decisions that differ by a single version or negation.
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

Start with `python3 examples/demo.py` for the two-agent handoff. Then replay the same redacted transcript corpus into fresh databases for rules + FTS5, local extraction + FTS5, and local extraction + hybrid search. Label desired decisions and tasks, include paraphrased questions, outdated decisions, and near-duplicates from a second project. Compare decision and task precision, Recall@5, stale-result rate, and scope leakage. Record cold and warm p50/p95 retrieval latency, ingestion lag, peak resident memory, and database growth independently. Kill the watcher mid-write and verify the next process neither loses a complete record nor duplicates memory. Keep all corpora and results local.
