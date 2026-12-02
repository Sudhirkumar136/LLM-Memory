"""Demonstrate a Claude Code to Codex handoff using synthetic transcripts."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ENTRY = Path(__file__).resolve().parents[1] / "memory.py"


def write_log(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            print(json.dumps(record), file=stream)


def demo(directory, use_ollama=False):
    root = Path(directory).resolve()
    project = root / "project"
    project.mkdir()
    claude_root, codex_root = root / "claude", root / "codex"

    def run(*args):
        return subprocess.check_output(
            [sys.executable, str(ENTRY), "--db", str(root / "state" / "memory.sqlite3"),
             *args, "--project", str(project)], text=True, timeout=180 if use_ollama else 10,
        )

    prompt = ("This repository's test runner is Vitest. We standardized on it last week."
              if use_ollama else "Decision [storage]: Use SQLite WAL for local storage.")
    next_step = "TODO [index]: Add the index migration."
    common = {"cwd": str(project), "sessionId": "fixture-claude"}
    write_log(
        claude_root / "project" / "fixture-claude.jsonl",
        {**common, "type": "user", "message": {"role": "user", "content": prompt}},
        {**common, "type": "assistant", "message": {"role": "assistant", "content": next_step}},
    )
    watch = ("watch", "--claude-root", str(claude_root), "--codex-root", str(codex_root), "--once")
    if use_ollama:
        watch += ("--ollama",)
    run(*watch)
    resumed = json.loads(run("recover", "--latest-session"))
    if use_ollama:
        if not any("Vitest" in item["text"] for item in resumed["decisions"]):
            mentions = json.loads(run("search", "Vitest"))["matches"]
            kinds = ", ".join(item["kind"] for item in mentions) or "no matching memory"
            raise AssertionError(f"Ollama did not extract Vitest as a decision ({kinds}).")
        query = "testing framework"
        lexical = json.loads(run("search", query))
        hybrid = json.loads(run("search", "--ollama", query))
        assert not any("Vitest" in item["text"] for item in lexical["matches"])
        assert hybrid["retrieval"] == "hybrid" and any(
            "Vitest" in item["text"] for item in hybrid["matches"]
        ), "The local embedding model did not retrieve the expected decision."
        print("Ollama extracted the unmarked Vitest decision and retrieved it by meaning.")
    else:
        assert resumed["decisions"][0]["text"] == "Use SQLite WAL for local storage."
    assert resumed["open_tasks"][0]["key"] == "index"
    assert resumed["checkpoint"]["session"] == "claude:fixture-claude"
    print("Claude session ended. A fresh process recovered:")
    print(f"  Decision: {resumed['decisions'][0]['text']}")
    print(f"  Open task: {resumed['open_tasks'][0]['text']}")
    write_log(
        codex_root / "2026" / "rollout-fixture.jsonl",
        {"type": "session_meta", "payload": {"cwd": str(project), "id": "fixture-codex"}},
        {"type": "event_msg", "payload": {"type": "agent_message",
                                         "message": "Done [index]: Added the index migration."}},
    )
    run(*watch)
    closed = json.loads(run("recover", "--latest-session"))
    assert closed["open_tasks"] == []
    assert closed["checkpoint"]["session"] == "codex:fixture-codex"
    print("Codex finished the task. The next recovery has zero open tasks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ollama", action="store_true", help="exercise real local models")
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="local-memory-demo-") as directory:
            demo(directory, args.ollama)
    except subprocess.CalledProcessError as error:
        sys.exit(f"Memory demo failed (engine exit status {error.returncode}).")
    except subprocess.TimeoutExpired:
        sys.exit("Memory demo timed out waiting for the engine.")
    except AssertionError as error:
        sys.exit(f"Memory demo failed: {error}")
