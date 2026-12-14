"""Command-line entry point."""

import argparse
import json
import logging
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

from .capture import RecentModel, monitor, tidy, undo
from .mcp import semantic_query, serve
from .projects import Scope
from .models import EMBED_MODEL, EXTRACT_MODEL, ModelError, Ollama, rules
from .store import KINDS, Store


def limit(value):
    count = int(value)
    if not 1 <= count <= 10:
        raise argparse.ArgumentTypeError("expected 1 to 10")
    return count


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Fully local memory for coding agents.")
    parser.add_argument("--db", type=Path,
                        default=os.environ.get("LOCAL_MEMORY_DB", base / ".local-memory/memory.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    watch = commands.add_parser("watch", help="poll opted-in transcript folders")
    watch.add_argument("--project", action="append", default=[], type=Path,
                       help="a project folder to watch (repeatable)")
    watch.add_argument("--workspace", action="append", default=[], type=Path,
                       help="a folder of projects; each git repository or first-level "
                            "folder in it is a project (repeatable)")
    watch.add_argument("--claude-root", type=Path, default=Path(
        os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "projects")
    watch.add_argument("--codex-root", type=Path, default=Path(
        os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "sessions")
    watch.add_argument("--agent", choices=("both", "claude", "codex"), default="both")
    watch.add_argument("--once", action="store_true", help="drain existing complete records and exit")
    watch.add_argument("--interval", type=float, default=3)
    watch.add_argument("--ollama", action="store_true", help="enable local extraction and embeddings")
    watch.add_argument("--extract-model", help="optional local Ollama chat model")
    watch.add_argument("--embed-model", help="optional local Ollama embedding model")
    watch.add_argument("--model-history-days", type=float,
                       default=float(os.environ.get("MEMORY_MODEL_HISTORY_DAYS") or 1),
                       help="use the model only for lines from the last N days; older lines "
                            "use the marker rules (-1: always use the model)")

    for name, help_text in (
        ("search", "find relevant memory"), ("recover", "recover unfinished work"),
        ("mcp", "serve read-only tools over stdio"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--project", required=True, type=Path,
                             help="the project folder, or any folder inside it")
        command.add_argument("--workspace", action="append", default=[], type=Path)
        command.add_argument("--include-user", action="store_true", help="include shared preferences")
        if name in ("search", "mcp"):
            command.add_argument("--ollama", action="store_true", help="enable local semantic search")
            command.add_argument("--embed-model")
        if name != "mcp":
            command.add_argument("--session", help="agent-prefixed ID, e.g. codex:session-id")
            command.add_argument("--limit", type=limit, default=4)
        if name == "search":
            command.add_argument("query")
        if name == "recover":
            command.add_argument("--latest-session", action="store_true")

    remember = commands.add_parser("remember", help="record an explicit memory")
    scope = remember.add_mutually_exclusive_group(required=True)
    scope.add_argument("--project", type=Path)
    scope.add_argument("--user", action="store_true", help="share a preference across projects")
    remember.add_argument("--workspace", action="append", default=[], type=Path)
    remember.add_argument("--session")
    remember.add_argument("--kind", choices=sorted(KINDS), required=True)
    remember.add_argument("--key", required=True)
    remember.add_argument("--done", action="store_true", help="close a task with this key")
    remember.add_argument("text")

    resolve = commands.add_parser("resolve", help="keep the chosen version of a conflicting memory")
    resolve.add_argument("id", type=int)
    cleanup = commands.add_parser(
        "tidy", help="hide stored repeats, answers from memory and requests (nothing is deleted)")
    mode = cleanup.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list what would be hidden")
    mode.add_argument("--undo", nargs="+", type=int, metavar="ID",
                      help="show these hidden memories again and keep them")
    args = parser.parse_args()
    for folder in getattr(args, "workspace", []) or []:
        if not folder.expanduser().is_dir():
            parser.error(f"--workspace {folder} is not an existing directory")
    project = scope = None
    if args.command == "watch":
        for folder in args.project:
            if not folder.expanduser().is_dir():
                parser.error(f"--project {folder} is not an existing directory")
        scope = Scope.from_env(args.project, args.workspace)
        if not scope:
            parser.error("watch needs at least one --project or --workspace")
    elif getattr(args, "project", None):
        if not args.project.expanduser().is_dir():
            parser.error("--project must be an existing directory")
        # Any folder inside a project maps to that project's memory.
        project = Scope.from_env(workspaces=args.workspace).resolve(args.project)
        if project is None:
            parser.error(f"{args.project} is not inside a configured project or workspace")
    session = getattr(args, "session", None)
    if session and not re.fullmatch(r"(claude|codex):[A-Za-z0-9_-]{1,128}", session):
        parser.error("--session must be an agent-prefixed transcript ID")
    if args.command == "watch" and (not math.isfinite(args.interval) or args.interval < 0.1):
        parser.error("--interval must be a finite number of at least 0.1 seconds")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    store = None
    try:
        use_ollama = getattr(args, "ollama", False)
        name = getattr(args, "embed_model", None) or (EMBED_MODEL if use_ollama else None)
        embedder = Ollama(name) if name else None
        store = Store(args.db)
        if args.command == "watch":
            roots = [(agent, root.expanduser().resolve()) for agent, root in (
                ("claude", args.claude_root), ("codex", args.codex_root),
            ) if args.agent in ("both", agent)]
            extraction_model = args.extract_model or (EXTRACT_MODEL if use_ollama else None)
            extractor = (RecentModel(Ollama(extraction_model).extract, args.model_history_days)
                         if extraction_model else rules)
            monitor(store, scope, roots, extractor, embedder, args.interval, args.once)
            return 0
        if args.command == "mcp":
            store.db.execute("PRAGMA query_only=ON")
            serve(store, project, args.include_user, embedder)
            return 0
        if args.command == "search":
            if not 1 <= len(args.query) <= 1000 or not args.query.strip():
                raise ValueError("query must contain 1–1000 characters")
            semantic = semantic_query(embedder, args.query)
            result = {
                "matches": store.search(project, args.query, session, args.include_user,
                                        args.limit, semantic),
                "retrieval": "hybrid" if semantic else "lexical",
            }
        elif args.command == "recover":
            result = store.recover(project, session, args.latest_session, args.include_user, args.limit)
        elif args.command == "tidy":
            if args.undo:
                result = {"restored": undo(store, args.undo)}
            else:
                result = {"hidden": tidy(store, apply=not args.dry_run), "applied": not args.dry_run}
        elif args.command == "remember":
            result = {"id": store.add(project, session, args.kind, args.key, args.text, args.done)}
        else:
            result = {"superseded": store.resolve(args.id)}
        print(json.dumps(result, indent=2))
    except (OSError, sqlite3.Error, ValueError, ModelError) as error:
        print(f"local-memory: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if store is not None:
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
