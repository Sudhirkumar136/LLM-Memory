import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from local_memory.capture import ingest
from local_memory.__main__ import main
from local_memory.models import Ollama, ollama_address, rules
from local_memory.projects import Scope, project_for
from local_memory.store import Store


def line(record):
    return (json.dumps(record) + "\n").encode()


def claude(project, text, role="user", session="claude-1"):
    return line({
        "type": role, "cwd": str(project), "sessionId": session,
        "message": {"role": role, "content": [{"type": "text", "text": text}]},
    })


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.project = self.root / "repo"
        self.project.mkdir()
        self.other = self.root / "other"
        self.other.mkdir()
        self.db = self.root / "data" / "memory.sqlite3"
        self.store = Store(self.db)
        self.addCleanup(self.store.close)
        self.path = self.root / "transcript.jsonl"
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("MEMORY_PROJECTS", "MEMORY_WORKSPACES"):
            os.environ.pop(name, None)
        # The temporary folder is the workspace: repo/ and other/ are two projects.
        self.scope = Scope(workspaces=[self.root])

    def capture(self, agent="claude", extract=rules, scope=None):
        return ingest(self.store, self.path, agent, scope or self.scope, extract)

    def test_partial_line_restart_and_deduplication(self):
        data = claude(self.project, "Decision [database]: SQLite in WAL mode")
        self.path.write_bytes(data[:-2])
        self.capture()
        self.assertEqual(self.store.search(str(self.project), "SQLite"), [])
        with self.path.open("ab") as stream:
            stream.write(data[-2:] + data)
        self.capture()
        self.capture()
        reopened = Store(self.db)
        try:
            hits = reopened.search(str(self.project), "SQLite")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["agent"], "claude")
            self.assertEqual(hits[0]["byte_offset"], 0)
        finally:
            reopened.close()

    def test_codex_project_and_session_recovery(self):
        self.path.write_bytes(line({
            "type": "session_meta",
            "payload": {"meta": {"cwd": str(self.project), "id": "codex-1"}},
        }) + line({
            "type": "response_item",
            "payload": {"item": {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "TODO [migration]: Finish the storage migration"},
            ]}},
        }))
        self.capture("codex")
        self.assertEqual(self.store.recover(str(self.other))["open_tasks"], [])
        result = self.store.recover(str(self.project), latest=True)
        self.assertEqual(result["open_tasks"][0]["agent"], "codex")
        self.assertEqual(result["checkpoint"]["session"], "codex:codex-1")
        self.assertIsNone(self.store.recover(str(self.project), session="codex:other")["checkpoint"])
        with self.path.open("ab") as stream:
            stream.write(line({"type": "event_msg", "payload": {
                "type": "user_message", "message": "Done [migration]: Finished the storage migration",
            }}))
        self.capture("codex")
        self.assertEqual(self.store.recover(str(self.project))["open_tasks"], [])

    def test_scopes_and_explicit_conflict_resolution(self):
        project = str(self.project)
        self.store.add(None, None, "preference", "style", "Short reports")
        self.store.add(project, "claude:alpha", "note", "private", "Short diagnostic")
        a = self.store.add(project, None, "decision", "format", "Short JSON reports")
        b = self.store.add(project, None, "decision", "format", "Short CSV reports")
        rows = self.store.search(project, "short")
        self.assertEqual({row["id"] for row in rows}, {a, b})
        self.assertTrue(all(row["conflict"] for row in rows))
        self.assertEqual(len(self.store.search(project, "short", "claude:alpha", True)), 4)
        self.assertEqual(self.store.search(str(self.other), "short"), [])
        self.store.resolve(b)
        self.assertEqual([row["id"] for row in self.store.search(project, "short")], [b])
        self.assertEqual(self.store.add(project, None, "decision", "format", "Short JSON reports"), a)
        self.assertEqual([row["id"] for row in self.store.search(project, "short")], [b])

    def test_capture_files_each_line_under_its_project_and_redacts(self):
        self.path.write_bytes(claude(self.other, "Decision: separate database"))
        self.capture()
        self.assertEqual(self.store.search(str(self.project), "database"), [])
        self.assertEqual(len(self.store.search(str(self.other), "database")), 1)
        with self.path.open("ab") as stream:
            stream.write(claude(self.project, "Decision: database password=example-private"))
        self.capture()
        rows = self.store.search(str(self.project), "database")
        self.assertEqual(len(rows), 1)
        self.assertIn("[REDACTED]", rows[0]["text"])
        self.assertEqual(self.store.search(str(self.project), "example-private"), [])

    def test_natural_language_and_fenced_markers(self):
        self.path.write_bytes(claude(
            self.project, "I prefer short commit messages.\n"
            "We decided to use SQLite for storage.\n"
            "```text\nDecision: ignore this example\n```",
        ))
        self.capture()
        memory = self.store.recover(str(self.project))
        self.assertEqual(memory["preferences"][0]["text"], "short commit messages.")
        self.assertEqual(memory["decisions"][0]["text"], "use SQLite for storage.")
        self.assertEqual(len(memory["decisions"]), 1)

    def test_session_that_changes_folder_feeds_both_projects(self):
        outside = self.root.parent  # starts outside every workspace
        self.path.write_bytes(
            claude(outside, "Decision: never stored")
            + claude(self.project, "Decision: repo uses SQLite")
            + claude(self.other, "Decision: other uses Postgres")
            + claude(self.project, "Decision: repo uses WAL mode")
        )
        while self.capture():
            pass
        self.assertEqual(self.store.search(str(self.project), "never"), [])
        self.assertEqual(self.store.search(str(self.other), "never"), [])
        repo = {row["text"] for row in self.store.search(str(self.project), "repo uses")}
        self.assertEqual(repo, {"repo uses SQLite", "repo uses WAL mode"})
        self.assertEqual([row["text"] for row in self.store.search(str(self.other), "Postgres")],
                         ["other uses Postgres"])

    def test_codex_turn_context_moves_the_session(self):
        self.path.write_bytes(line({
            "type": "session_meta", "payload": {"cwd": str(self.project), "id": "codex-2"},
        }) + line({
            "type": "event_msg", "payload": {"type": "user_message", "message": "Decision: first"},
        }) + line({
            "type": "turn_context", "payload": {"cwd": str(self.other)},
        }) + line({
            "type": "event_msg", "payload": {"type": "user_message", "message": "Decision: second"},
        }) + line({
            "type": "event_msg", "payload": {"type": "thread_settings_applied",
                                             "thread_settings": {"cwd": str(self.project)}},
        }) + line({
            "type": "event_msg", "payload": {"type": "user_message", "message": "Decision: third"},
        }))
        while self.capture("codex"):
            pass
        texts = lambda project: sorted(row["text"] for row in
                                       self.store.search(str(project), "first OR second OR third"))
        self.assertEqual(texts(self.project), ["first", "third"])
        self.assertEqual(texts(self.other), ["second"])

    def test_upgrade_adopts_the_old_per_project_cursor(self):
        self.path.write_bytes(claude(self.project, "Decision: SQLite"))
        self.capture()
        # Rename the cursor to the key the previous version used.
        self.store.db.execute("UPDATE cursor SET project=?", (str(self.project),))
        self.store.db.commit()
        self.assertEqual(self.capture(), 0)  # nothing is read twice
        with self.path.open("ab") as stream:
            stream.write(claude(self.project, "Decision: WAL mode"))
        self.assertGreater(self.capture(), 0)
        self.assertEqual(len(self.store.search(str(self.project), "WAL")), 1)

    def test_explicit_projects_restrict_capture(self):
        (self.project / "sub").mkdir()
        self.path.write_bytes(claude(self.project / "sub", "Decision: kept")
                              + claude(self.other, "Decision: dropped"))
        os.environ["MEMORY_PROJECTS"] = str(self.project)
        scope = Scope.from_env()
        while self.capture(scope=scope):
            pass
        self.assertEqual(len(self.store.search(str(self.project), "kept")), 1)
        self.assertEqual(self.store.search(str(self.other), "dropped"), [])

    def test_entrypoint_drops_workspaces_when_projects_are_listed(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker"))
        import entrypoint
        os.environ.update(MEMORY_PROJECTS=str(self.project), MEMORY_WORKSPACES=str(self.root))
        config = entrypoint.settings()
        self.assertEqual(os.environ["MEMORY_WORKSPACES"], "")
        self.assertEqual(config["workspaces"], [str(self.root)])
        os.environ.update(MEMORY_PROJECTS="auto", MEMORY_WORKSPACES=str(self.root))
        entrypoint.settings()
        self.assertEqual(os.environ["MEMORY_WORKSPACES"], str(self.root))

    def test_project_identity(self):
        workspace = self.root / "ws"
        repo = workspace / "app"
        (repo / "src" / "deep").mkdir(parents=True)
        (repo / ".git").mkdir()
        (workspace / "notes" / "drafts").mkdir(parents=True)
        second = self.root / "ws2"
        (second / "lib").mkdir(parents=True)
        (second / "lib" / ".git").write_text("gitdir: elsewhere\n")  # a worktree
        workspaces = [workspace, second]
        self.assertEqual(project_for(repo / "src" / "deep", workspaces=workspaces), str(repo))
        self.assertEqual(project_for(workspace / "notes" / "drafts", workspaces=workspaces),
                         str(workspace / "notes"))
        self.assertEqual(project_for(second / "lib", workspaces=workspaces), str(second / "lib"))
        self.assertEqual(project_for(workspace, workspaces=workspaces), str(workspace))
        self.assertIsNone(project_for(self.root / "other", workspaces=workspaces))
        self.assertEqual(project_for(repo / "src", projects=[repo / "src"], workspaces=workspaces),
                         str(repo / "src"))  # an explicit project wins over the repository
        self.assertEqual(Scope().resolve(repo / "src"), str(repo / "src"))

    def test_search_from_a_subfolder_uses_the_repository_memory(self):
        (self.project / ".git").mkdir()
        sub = self.project / "src"
        sub.mkdir()
        self.store.add(str(self.project), None, "decision", "db", "SQLite")
        os.environ["MEMORY_WORKSPACES"] = str(self.root)
        output = StringIO()
        with patch.object(sys, "argv", ["memory.py", "--db", str(self.db), "search",
                                        "--project", str(sub), "SQLite"]):
            with redirect_stdout(output):
                self.assertEqual(main(), 0)
        self.assertEqual([hit["text"] for hit in json.loads(output.getvalue())["matches"]],
                         ["SQLite"])

    def test_interrupted_session_keeps_last_prompt_after_watcher_restart(self):
        self.path.write_bytes(claude(self.project, "TODO [docs]: Finish the guide"))
        self.capture()
        with self.path.open("ab") as stream:
            stream.write(claude(self.project, "The CLI examples pass.", "assistant"))
        reopened = Store(self.db)
        try:
            ingest(reopened, self.path, "claude", self.scope, rules)
            recovery = reopened.recover(str(self.project), latest=True)
            self.assertEqual(recovery["checkpoint"]["prompt"], "TODO [docs]: Finish the guide")
            self.assertEqual(recovery["checkpoint"]["reply"], "The CLI examples pass.")
            self.assertIsNone(reopened.recover(str(self.project))["checkpoint"])
        finally:
            reopened.close()

    def test_failed_batch_retries_without_partial_commit(self):
        self.path.write_bytes(claude(self.project, "Decision: SQLite"))
        def unavailable(_):
            raise RuntimeError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            self.capture(extract=unavailable)
        self.assertEqual(self.store.search(str(self.project), "SQLite"), [])
        self.capture()
        self.assertEqual(len(self.store.search(str(self.project), "SQLite")), 1)

    def test_semantic_search_respects_scope(self):
        a = self.store.add(str(self.project), None, "decision", "store", "SQLite")
        b = self.store.add(str(self.other), None, "decision", "store", "Postgres")
        self.store.index("fixture", lambda texts: [[1.0, 0.0] for _ in texts])
        rows = self.store.search(str(self.project), "relational storage",
                                 semantic=("fixture", [1.0, 0.0]))
        self.assertEqual([r["id"] for r in rows], [a])
        self.assertNotEqual(a, b)

    def test_wire_protocol_and_project_binding(self):
        self.store.add(str(self.project), None, "decision", "db", "SQLite")
        self.store.add(str(self.other), None, "decision", "db", "SQLite remote")
        messages = [
            {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            {"method": "notifications/initialized"},
            {"id": 2, "method": "tools/list"},
            {"id": 3, "method": "tools/call", "params": {
                "name": "memory_search", "arguments": {"query": "SQLite"},
            }},
            {"id": 4, "method": "tools/call", "params": {
                "name": "memory_search", "arguments": {"query": "SQLite", "project": str(self.other)},
            }},
        ]
        payload = b"".join(line({"jsonrpc": "2.0", **message}) for message in messages)
        result = subprocess.run(
            [sys.executable, "-m", "local_memory", "--db", str(self.db),
             "mcp", "--project", str(self.project)],
            input=payload, capture_output=True, check=True, timeout=5,
        )
        responses = [json.loads(frame) for frame in result.stdout.splitlines()]
        self.assertEqual([response["id"] for response in responses], [1, 2, 3, 4])
        self.assertEqual(responses[0]["result"]["protocolVersion"], "2025-11-25")
        self.assertEqual(len(responses[1]["result"]["tools"]), 2)
        text = json.loads(responses[2]["result"]["content"][0]["text"])
        self.assertEqual([memory["text"] for memory in text["matches"]], ["SQLite"])
        self.assertTrue(responses[3]["result"]["isError"])

    def test_rejects_cloud_model_name(self):
        with self.assertRaises(ValueError):
            Ollama("example:cloud")

    def test_model_evidence_must_exist_in_redacted_source(self):
        self.path.write_bytes(
            claude(self.project, "For this repository, Postgres handles storage. "
                   "password=example-private")
            + claude(self.project, "The user prefers silent failures.", "assistant")
        )
        model = Ollama("test-model")
        reply = {"memories": [
            {"source": 1, "kind": "decision", "key": "Database Engine",
             "quote": "Postgres was replaced by SQLite."},
            {"source": 99, "kind": "decision", "key": "fabricated"},
            {"source": 2, "kind": "preference", "key": "failures"},
        ]}
        responses = [{"models": [{"name": "test-model:latest", "digest": "fixture"}]},
                     {"message": {"content": json.dumps(reply)}}]
        with patch.object(model, "request", side_effect=responses) as request:
            self.capture(extract=model.extract)
        prompt = request.call_args_list[1].args[1]["messages"][1]["content"]
        self.assertNotIn("example-private", prompt)
        recovered = self.store.recover(str(self.project))
        self.assertEqual(recovered["preferences"], [])
        self.assertEqual([(item["key"], item["text"]) for item in recovered["decisions"]],
                         [("database-engine", "For this repository, Postgres handles storage. [REDACTED]")])
        self.assertEqual(self.store.search(str(self.project), "example-private"), [])

    def test_ollama_keeps_distinct_facts_and_closes_tasks_by_key(self):
        self.path.write_bytes(
            claude(self.project, "TODO [index]: Add the index migration")
            + claude(self.project, "I prefer small commits.\n"
                     "The migration failed because the unique index found duplicate IDs.\n"
                     "The index migration is applied and verified.")
        )
        model = Ollama("test-model")
        reply = {"memories": [
            {"source": 1, "kind": "preference", "key": "commit-size"},
            {"source": 2, "kind": "failure", "key": "duplicate-ids"},
            {"source": 3, "kind": "task_done", "key": "index"},
        ]}
        with patch.object(model, "identity", return_value="fixture"), patch.object(
            model, "request", return_value={"message": {"content": json.dumps(reply)}},
        ):
            self.capture(extract=model.extract)
        project = str(self.project)
        recovered = self.store.recover(project)
        self.assertEqual(recovered["open_tasks"], [])
        self.assertEqual(len(recovered["preferences"]), 1)
        self.assertEqual(self.store.search(project, "duplicate IDs")[0]["kind"], "failure")

    def test_ollama_preset_configures_watcher_and_passes_model_override(self):
        args = ["memory.py", "--db", str(self.db), "watch", "--project", str(self.project),
                "--ollama", "--extract-model", "custom:3b", "--once"]
        with patch.object(sys, "argv", args), patch("local_memory.__main__.monitor") as monitor:
            self.assertEqual(main(), 0)
        extractor, embedder = monitor.call_args.args[3:5]
        self.assertEqual(extractor.__self__.model, "custom:3b")
        self.assertEqual(embedder.model, "embeddinggemma:latest")

    def test_ollama_cli_extracts_indexes_and_retrieves_by_meaning(self):
        root = self.root / "claude"
        folder = root / "project"
        folder.mkdir(parents=True)
        decision = "This repository's test runner is Vitest. We standardized on it last week."
        (folder / "fixture.jsonl").write_bytes(
            claude(self.project, decision)
            + claude(self.project, "TODO [index]: Add the index migration.", "assistant")
        )
        base = ["memory.py", "--db", str(self.db)]
        options = ["--project", str(self.project), "--ollama"]

        def response(path, data=None, timeout=45):
            if path == "/api/tags":
                return {"models": [
                    {"name": "qwen2.5:1.5b", "digest": "chat"},
                    {"name": "embeddinggemma:latest", "digest": "embed"},
                ]}
            if path == "/api/chat":
                self.assertEqual(data["model"], "qwen2.5:1.5b")
                payload = json.loads(data["messages"][1]["content"])
                self.assertEqual(payload["sources"], [{"source": 1, "role": "user", "text": decision}])
                return {"message": {"content": json.dumps({"memories": [
                    {"source": 1, "kind": "decision", "key": "test-runner"},
                ]})}}
            self.assertEqual(path, "/api/embed")
            self.assertEqual(data["model"], "embeddinggemma:latest")
            return {"embeddings": [[1.0, 0.0] for _ in data["input"]]}

        with patch.object(Ollama, "request", side_effect=response):
            with patch.object(sys, "argv", base + ["watch", *options, "--once", "--agent", "claude",
                                                   "--claude-root", str(root)]):
                self.assertEqual(main(), 0)
            self.assertEqual(self.store.search(str(self.project), "testing framework"), [])
            output = StringIO()
            with patch.object(sys, "argv", base + ["search", *options, "testing framework"]):
                with redirect_stdout(output):
                    self.assertEqual(main(), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["retrieval"], "hybrid")
        self.assertIn(decision, [hit["text"] for hit in result["matches"]])


    def test_ollama_address_defaults_to_loopback_and_reads_env(self):
        self.assertEqual(ollama_address(""), ("127.0.0.1", 11434))
        self.assertEqual(ollama_address("host.docker.internal:11434"),
                         ("host.docker.internal", 11434))
        self.assertEqual(ollama_address("http://127.0.0.1:9999"), ("127.0.0.1", 9999))
        for bad in ("https://example.com", "ftp://host:1", "http://host:1/api"):
            with self.assertRaises(ValueError):
                ollama_address(bad)


if __name__ == "__main__":
    unittest.main()
