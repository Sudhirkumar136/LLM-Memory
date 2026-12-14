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

from local_memory.capture import ingest, tidy, undo
from local_memory.__main__ import main
from local_memory.models import Ollama, chunks, ollama_address, rules, same_claim, statements
from local_memory.projects import Scope, project_for
from local_memory.store import SCHEMA, Store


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

    def test_model_does_not_repeat_a_message_that_has_a_marker(self):
        self.path.write_bytes(claude(
            self.project, "Use Postgres SKIP LOCKED: it needs no new service and the job "
            "commits with the order.\nDecision [email-queue]: Postgres SKIP LOCKED, not Redis.\n"
            "Order emails are retried at most five times."))
        model = Ollama("test-model")
        reply = {"memories": [{"source": 1, "kind": "decision", "key": "queue"},
                              {"source": 2, "kind": "note", "key": "retries"}]}
        with patch.object(model, "identity", return_value="fixture"), patch.object(
            model, "request", return_value={"message": {"content": json.dumps(reply)}},
        ):
            self.capture(extract=model.extract)
        rows = self.store.db.execute("SELECT kind, key FROM memory ORDER BY id").fetchall()
        self.assertEqual([tuple(row) for row in rows],
                         [("decision", "email-queue"), ("note", "retries")])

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
        self.assertEqual(extractor.extract.__self__.model, "custom:3b")
        self.assertEqual(extractor.days, 1)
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

    # Real rows from a demo run: one user line, the reply that confirmed it,
    # an earlier marker, and the answer a new session gave from memory.
    MARKER = "Postgres with SELECT ... FOR UPDATE SKIP LOCKED, not Redis + BullMQ."
    USER = ("send order-confirmation emails through a Postgres job table polled with SELECT ... "
            "FOR UPDATE SKIP LOCKED instead of Redis and BullMQ, because we do not want to run "
            "another service in production. Please just acknowledge this in one sentence, "
            "no code changes.")
    REPLY = ("Got it: order-confirmation emails go through a Postgres job table polled with "
             "`SELECT ... FOR UPDATE SKIP LOCKED` instead of Redis and BullMQ, so production "
             "doesn't need another service, and my saved notes already have this decision.")
    FLIP = "Redis with BullMQ, not Postgres SKIP LOCKED."
    WEBHOOK = "Use Postgres with SELECT ... FOR UPDATE SKIP LOCKED for webhook retries."

    def test_same_claim_matches_restatements_but_not_changes(self):
        for first, second in ((self.USER, self.REPLY), (self.MARKER, self.USER),
                              (self.MARKER, self.REPLY)):
            self.assertTrue(same_claim(first, second), (first, second))
        for first, second in (
            (self.MARKER, self.FLIP), (self.MARKER, self.WEBHOOK), (self.USER, self.WEBHOOK),
            (self.USER, "Actually we decided to use Redis with BullMQ instead of Postgres"),
            ("Use Postgres", "Use Postgres SKIP LOCKED for webhook retries"),
            ("I prefer tabs over spaces", "I prefer spaces over tabs"),
            ("Short JSON reports", "Short CSV reports"),
            ("Use Redis for the cache and Postgres for background jobs",
             "Use Postgres for the cache and Redis for background jobs"),
            (self.USER, "Use SQLite in WAL mode for local storage."),
        ):
            self.assertFalse(same_claim(first, second), (first, second))

    def remember(self, key, text, conversation, offset=0):
        return self.store.record(str(self.project), None, "decision", key, text, "claude",
                                 conversation, "t.jsonl", offset, f"2026-12-02T07:15:{offset:02d}")

    def test_one_conversation_keeps_the_first_wording(self):
        with self.store.transaction():
            first = self.remember("df94f8aaa1e5d263cc76", self.USER, "claude:one", 1)
            again = self.remember("order-confirmation-emails", self.REPLY, "claude:one", 2)
            changed = self.remember("queue", "Actually we decided to use Redis with BullMQ "
                                    "instead of Postgres", "claude:one", 3)
            elsewhere = self.remember("email-queue", self.MARKER, "claude:two", 4)
        self.assertEqual(again, first)
        self.assertNotIn(changed, (first, elsewhere))
        self.assertNotEqual(elsewhere, first)
        # Manual entries are always stored as written.
        self.assertNotEqual(self.store.add(str(self.project), None, "decision", "x", self.REPLY),
                            first)

    def test_retrieval_folds_restatements_and_keeps_contradictions(self):
        with self.store.transaction():
            marker = self.remember("email-queue", self.MARKER, "claude:one", 1)
            user = self.remember("df94f8aaa1e5d263cc76", self.USER, "claude:two", 2)
            webhook = self.remember("webhook", self.WEBHOOK, "claude:two", 3)
            flip = self.remember("email-queue", self.FLIP, "claude:three", 4)
        project = str(self.project)
        decisions = self.store.recover(project)["decisions"]
        self.assertEqual([d["id"] for d in decisions], [flip, webhook, user])
        self.assertEqual(decisions[2]["duplicates"], [marker])
        self.assertTrue(decisions[0]["conflict"])  # same key, opposite choice
        hits = self.store.search(project, "Postgres Redis BullMQ SKIP LOCKED", limit=2)
        self.assertEqual(len(hits), 2)
        # The marker and the user line are one choice, so at most one of them is shown.
        shown = [hit["id"] for hit in hits]
        self.assertEqual(len(set(shown) & {marker, user}), 1 if set(shown) & {marker, user} else 0)
        # A restatement under the same key is a repeat, not a conflict.
        self.store.resolve(user)
        with self.store.transaction():
            self.remember("df94f8aaa1e5d263cc76", self.REPLY, "claude:four", 5)
        (top,) = [d for d in self.store.recover(project)["decisions"] if self.USER in d["text"]
                  or self.REPLY in d["text"]]
        self.assertFalse(top["conflict"])

    def test_answer_from_memory_is_not_captured_again(self):
        tool = line({"type": "assistant", "cwd": str(self.project), "sessionId": "claude-1",
                     "message": {"role": "assistant", "content": [{
                         "type": "tool_use", "name": "mcp__local-memory__memory_search",
                         "input": {"query": "email queue"}}]}})
        result = line({"type": "user", "cwd": str(self.project), "sessionId": "claude-1",
                       "message": {"role": "user", "content": [{
                           "type": "tool_result", "content": "[...]"}]}})

        def echo(messages):
            # Stands in for a model that labels every assistant line a decision.
            return rules(messages) + [(i, "decision", "echo", m["text"].splitlines()[0], False)
                                      for i, m in enumerate(messages) if m["role"] == "assistant"]

        self.path.write_bytes(claude(self.project, "Which queue did we pick?") + tool + result)
        self.capture(extract=echo)
        # The answer arrives in a later batch, after the cursor was saved.
        with self.path.open("ab") as stream:
            stream.write(claude(self.project, "Emails use a Postgres job table, not Redis.\n"
                                "Decision [cache]: Keep Redis for the page cache", "assistant"))
        self.capture(extract=echo)
        texts = [d["text"] for d in self.store.recover(str(self.project))["decisions"]]
        self.assertEqual(texts, ["Keep Redis for the page cache"])
        # The next prompt starts a normal turn again.
        with self.path.open("ab") as stream:
            stream.write(claude(self.project, "Ok.") +
                         claude(self.project, "Invoices go through S3 lifecycle rules.", "assistant"))
        self.capture(extract=echo)
        texts = [d["text"] for d in self.store.recover(str(self.project))["decisions"]]
        self.assertIn("Invoices go through S3 lifecycle rules.", texts)

    def test_version_one_database_gains_the_recall_column(self):
        self.store.close()
        old = self.root / "old.sqlite3"
        fd = os.open(old, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        import sqlite3
        db = sqlite3.connect(old)
        db.executescript(SCHEMA.replace("    recall INTEGER NOT NULL DEFAULT 0,\n", "")
                         + "PRAGMA user_version=1;")
        db.execute("INSERT INTO cursor VALUES('s','*','i',5,'a','x','/')")
        db.commit()
        db.close()
        upgraded = Store(old)
        try:
            self.assertEqual(upgraded.db.execute("PRAGMA user_version").fetchone()[0], 2)
            self.assertEqual(upgraded.cursor("s", "*")["recall"], 0)
        finally:
            upgraded.close()
        self.store = Store(self.db)
        self.addCleanup(self.store.close)

    def test_requests_and_questions_are_not_sent_to_the_model(self):
        self.assertEqual(list(statements(
            "Using only the local-memory MCP tool memory_search (not your own saved notes), "
            "find which queue we decided to use and why. Quote what the tool returned.")), [])
        self.assertEqual(list(statements(
            "We need a queue for emails. We already use Postgres. Choose between Redis and "
            "Postgres. Answer in three short sentences.")),
            ["We need a queue for emails. We already use Postgres."])
        self.assertEqual(list(statements("We use pnpm. Can you update the lockfile? Tests use Vitest.")),
                         ["We use pnpm.", "Tests use Vitest."])
        self.assertEqual(list(statements("Poll with SELECT ... FOR UPDATE SKIP LOCKED.")),
                         ["Poll with SELECT ... FOR UPDATE SKIP LOCKED."])
        for statement in ("Search results are cached for an hour.", "Recall is measured at 5.",
                          "Find-and-replace runs before formatting.",
                          "The local_memory package has no dependencies.",
                          "Answer caching is per user."):
            self.assertEqual(list(statements(statement)), [statement])

    def test_tool_listings_do_not_count_as_answering_from_memory(self):
        listing = line({"type": "attachment", "cwd": str(self.project), "sessionId": "claude-1",
                        "attachment": {"tools": ["mcp__local-memory__memory_search",
                                                 "mcp__local-memory__memory_recover"]}})
        tool_search = line({"type": "assistant", "cwd": str(self.project), "sessionId": "claude-1",
                            "message": {"role": "assistant", "content": [{
                                "type": "tool_use", "name": "ToolSearch",
                                "input": {"query": "select:mcp__local-memory__memory_search"}}]}})

        def every_reply(messages):
            return [(i, "decision", "reply", m["text"], False)
                    for i, m in enumerate(messages) if m["role"] == "assistant"]

        self.path.write_bytes(claude(self.project, "Pick a queue.") + listing + tool_search
                              + claude(self.project, "Emails go through a Postgres job table.",
                                       "assistant"))
        self.capture(extract=every_reply)
        self.assertEqual([d["text"] for d in self.store.recover(str(self.project))["decisions"]],
                         ["Emails go through a Postgres job table."])

    def test_codex_memory_calls_are_recognised(self):
        from local_memory.capture import calls_memory
        self.assertTrue(calls_memory({"type": "event_msg", "payload": {
            "type": "item_completed", "item": {"type": "McpToolCall", "server": "local_memory",
                                               "tool": "memory_search"}}}, "codex"))
        self.assertTrue(calls_memory({"type": "response_item", "payload": {
            "type": "custom_tool_call", "name": "exec",
            "input": "await tools.mcp__local_memory__memory_recover({})"}}, "codex"))
        self.assertFalse(calls_memory({"type": "response_item", "payload": {
            "type": "custom_tool_call_output", "output": "mcp__local_memory__memory_search"}},
            "codex"))
        self.assertFalse(calls_memory({"type": "event_msg", "payload": {
            "type": "item_completed", "item": {"type": "CommandExecution",
                                               "command": ["grep", "memory_search"]}}}, "codex"))

    def test_model_task_needs_work_to_do(self):
        self.path.write_bytes(claude(self.project, "Order volume is low, so polling is cheap.\n"
                                     "We still need a retry limit for failed emails."))
        model = Ollama("test-model")
        reply = {"memories": [{"source": 1, "kind": "task", "key": "volume"},
                              {"source": 2, "kind": "task", "key": "retry-limit"}]}
        with patch.object(model, "identity", return_value="fixture"), patch.object(
            model, "request", return_value={"message": {"content": json.dumps(reply)}},
        ):
            self.capture(extract=model.extract)
        tasks = self.store.recover(str(self.project))["open_tasks"]
        self.assertEqual([task["key"] for task in tasks], ["retry-limit"])

    def test_natural_decision_keeps_the_statement_and_a_readable_key(self):
        self.path.write_bytes(claude(self.project,
            "We decided to send order emails through a Postgres job table. "
            "Please just acknowledge this in one sentence, no code changes."))
        self.capture()
        (decision,) = self.store.recover(str(self.project))["decisions"]
        self.assertEqual((decision["key"], decision["text"]),
                         ("send-order-emails-postgres-job-table",
                          "send order emails through a Postgres job table."))

    def test_batch_that_keeps_timing_out_falls_back_to_rules(self):
        from local_memory.models import ModelError
        self.path.write_bytes(claude(self.project, "Decision [db]: SQLite in WAL mode"))

        def slow(messages):
            raise ModelError("cannot use local Ollama (TimeoutError)", timed_out=True)

        def down(messages):
            raise ModelError("cannot use local Ollama (ConnectionRefusedError)")

        with self.assertRaises(ModelError):
            self.capture(extract=down)
        with self.assertRaises(ModelError):
            self.capture(extract=down)
        with self.assertRaises(ModelError):
            self.capture(extract=slow)
        self.assertEqual(self.store.recover(str(self.project))["decisions"], [])
        self.capture(extract=slow)  # second timeout on the same batch
        self.assertEqual([d["text"] for d in self.store.recover(str(self.project))["decisions"]],
                         ["SQLite in WAL mode"])

    def test_old_history_uses_rules_and_recent_lines_use_the_model(self):
        from local_memory.capture import RecentModel
        calls = []

        def model(messages):
            calls.append(len(messages))
            return []

        recent = RecentModel(model, 1)
        old = [{"role": "user", "text": "Decision [db]: SQLite", "time": "2020-01-01T00:00:00.000000+00:00"}]
        self.assertEqual([c[2] for c in recent(old)], ["db"])
        self.assertEqual(calls, [])
        recent([{"role": "user", "text": "hello", "time": "2999-01-01T00:00:00.000000+00:00"}])
        self.assertEqual(calls, [1])
        RecentModel(model, -1)(old)
        self.assertEqual(calls, [1, 1])

    def test_one_failing_transcript_does_not_stop_the_others(self):
        from local_memory.capture import scan
        from local_memory.models import ModelError
        root = self.root / "claude"
        for name, text in (("a", "Decision [x]: first"), ("b", "Decision [y]: second")):
            (root / name).mkdir(parents=True)
            (root / name / "t.jsonl").write_bytes(claude(self.project, text, session=name))

        def flaky(messages):
            if "first" in messages[0]["text"]:
                raise ModelError("cannot use local Ollama (ConnectionResetError)")
            return rules(messages)

        self.assertTrue(scan(self.store, self.scope, [("claude", root)], flaky))
        self.assertEqual([d["text"] for d in self.store.recover(str(self.project))["decisions"]],
                         ["second"])

    def test_codex_progress_lines_and_restated_notes_are_not_new_memories(self):
        def every_reply(messages):
            return rules(messages) + [(i, "note" if "Noted" in m["text"] else "decision", f"reply-{i}", m["text"], False)
                                      for i, m in enumerate(messages) if m["role"] == "assistant"]

        def codex_message(role, text, phase=None):
            item = {"type": "message", "role": role, "content": [{"type": "output_text" if role == "assistant" else "input_text", "text": text}]}
            if phase:
                item["phase"] = phase
            return line({"type": "response_item", "payload": item})

        self.path.write_bytes(
            line({"type": "session_meta", "payload": {"meta": {"cwd": str(self.project), "id": "codex-9"}}})
            + codex_message("user", "We decided to store uploaded invoices in S3 with a 90-day "
                            "lifecycle rule instead of keeping them on the API server disk, because "
                            "the disk is not backed up.")
            + codex_message("assistant", "I'll look up the invoice storage decision.", "commentary")
            + codex_message("assistant", "Noted: uploaded invoices go to S3 with a 90-day lifecycle "
                            "rule, not the API server disk, since the disk isn't backed up.",
                            "final_answer"))
        self.capture(agent="codex", extract=every_reply)
        rows = self.store.db.execute("SELECT kind, text FROM memory ORDER BY id").fetchall()
        self.assertEqual([tuple(row) for row in rows],
                         [("decision", "store uploaded invoices in S3 with a 90-day lifecycle rule "
                                       "instead of keeping them on the API server disk, because the "
                                       "disk is not backed up.")])

    def test_claude_text_before_a_tool_call_is_narration(self):
        def every_reply(messages):
            return [(i, "decision", f"reply-{i}", m["text"], False)
                    for i, m in enumerate(messages) if m["role"] == "assistant"]

        def assistant(text, stop):
            return line({"type": "assistant", "cwd": str(self.project), "sessionId": "claude-1",
                         "message": {"role": "assistant", "stop_reason": stop,
                                     "content": [{"type": "text", "text": text}]}})

        self.path.write_bytes(claude(self.project, "Pick a queue.")
                              + assistant("Backfill is running; checking the queue next.", "tool_use")
                              + assistant("Emails go through a Postgres job table.", "end_turn"))
        self.capture(extract=every_reply)
        self.assertEqual([d["text"] for d in self.store.recover(str(self.project))["decisions"]],
                         ["Emails go through a Postgres job table."])

    def test_reply_that_drops_the_alternative_is_still_a_repeat(self):
        decision = ("send password-reset emails through Amazon SES instead of SendGrid, "
                    "because SES is already approved by security.")
        with self.store.transaction():
            first = self.remember("ses", decision, "codex:one", 1)
            reply = self.remember("email-service", "Understood, we’ll send password-reset emails "
                                  "through Amazon SES because security has already approved it.",
                                  "codex:one", 2)
            change = self.remember("switch", "Actually let's send password-reset emails through "
                                   "SendGrid.", "codex:one", 3)
        self.assertEqual(reply, first)
        self.assertNotEqual(change, first)
        # Across conversations the strict test still applies.
        self.assertFalse(same_claim(decision, "Understood, we’ll send password-reset emails "
                                    "through Amazon SES because security has already approved it."))

    def test_model_takes_only_closures_and_failures_from_agent_replies(self):
        self.path.write_bytes(
            claude(self.project, "<command-name>/init</command-name>")
            + claude(self.project, "me@mac app % python deploy.py --env uat")
            + claude(self.project, "Deploys go through the uat bucket first.")
            + claude(self.project, "I updated CLAUDE.md.\nThe deploy failed because theme.json "
                     "lacks 8 colours.\nDecision [cdn]: CloudFront in front of S3", "assistant"))
        model = Ollama("test-model")
        reply = {"memories": [{"source": number, "kind": kind, "key": f"k{number}"}
                              for number, kind in ((1, "decision"), (2, "decision"),
                                                   (3, "failure"))]}
        with patch.object(model, "identity", return_value="fixture"), patch.object(
            model, "request", return_value={"message": {"content": json.dumps(reply)}},
        ) as request:
            self.capture(extract=model.extract)
        sources = json.loads(request.call_args.args[1]["messages"][1]["content"])["sources"]
        self.assertEqual([source["text"] for source in sources], [
            "Deploys go through the uat bucket first.", "I updated CLAUDE.md.",
            "The deploy failed because theme.json lacks 8 colours."])
        rows = self.store.db.execute("SELECT kind, text FROM memory ORDER BY id").fetchall()
        self.assertEqual(sorted(tuple(row) for row in rows), sorted([
            ("decision", "CloudFront in front of S3"),
            ("decision", "Deploys go through the uat bucket first."),
            ("failure", "The deploy failed because theme.json lacks 8 colours.")]))

    def test_agent_note_prose_and_tool_text_are_not_markers(self):
        self.path.write_bytes(
            claude(self.project, "Note: deploy.py has no uat env. Let me check.\n"
                   "Note [deploy-env]: uat deploys need the mfl profile", "assistant")
            + claude(self.project, "[external_agent_tool_result]\nNote [x]: copied tool output",
                     "assistant")
            + claude(self.project, "Note: the staging bucket is shared"))
        self.capture()
        rows = self.store.db.execute("SELECT key, text FROM memory ORDER BY id").fetchall()
        self.assertEqual([tuple(row) for row in rows], [
            ("deploy-env", "uat deploys need the mfl profile"),
            ("staging-bucket-shared", "the staging bucket is shared")])

    def test_long_lines_split_between_sentences(self):
        first = "Postgres polling handles the low volume easily. " * 6
        text = first + "BullMQ's extra throughput isn't worth running Redis."
        pieces = chunks(text.strip())
        self.assertEqual(pieces[-1].split(". ")[-1], "BullMQ's extra throughput isn't worth running Redis.")
        self.assertTrue(all(len(piece) <= 400 and piece.endswith(".") for piece in pieces))
        self.assertEqual(" ".join(pieces), text.strip())

    def test_tidy_hides_what_capture_would_no_longer_store(self):
        project = str(self.project)
        tool = line({"type": "assistant", "cwd": project, "sessionId": "claude-1",
                     "message": {"role": "assistant", "content": [{
                         "type": "tool_use", "name": "mcp__local-memory__memory_search"}]}})
        answer = claude(self.project, "Emails use a Postgres job table, not Redis.\n"
                        "Decision [cache]: Keep Redis for the page cache", "assistant")
        prefix = claude(self.project, "Which queue?") + tool
        self.path.write_bytes(prefix + answer)
        source, offset = str(self.path.resolve()), len(prefix)

        def old(key, text, conversation="claude:claude-1", at=offset):
            # Rows an earlier version stored.
            return self.store.db.execute(
                """INSERT INTO memory(project,session,kind,key,text,fingerprint,agent,
                       source_session,source,byte_offset,observed_at)
                   VALUES (?,'', 'decision',?,?,?,'claude',?,?,?,'2026-12-01')""",
                (project, key, text, text.casefold(), conversation, source, at)).lastrowid

        echo = old("queue", "Emails use a Postgres job table, not Redis.")
        marker = old("cache", "Keep Redis for the page cache")
        first = old("df94f8aaa1e5d263cc76", self.USER, "claude:two", 0)
        repeat = old("b", self.REPLY, "claude:two", 0)
        request = old("c", "Using only the local-memory MCP tool memory_search, find which "
                      "queue we use. Quote what the tool returned.", "claude:three", 0)
        elsewhere = old("d", self.MARKER, "claude:four", 0)
        manual = self.store.add(project, None, "decision", "e", "Should we shard later?")
        preview = tidy(self.store, apply=False)
        reasons = {item["id"]: item["reason"] for item in preview}
        self.assertEqual(reasons, {echo: "answer from memory or progress narration", first: "request after the statement",
                                   repeat: "repeat in one conversation",
                                   request: "request, question or pasted terminal output"})
        self.assertEqual(len(self.store.recover(project, limit=10)["decisions"]), 5)
        result = {item["id"]: item for item in tidy(self.store)}
        states = dict(self.store.db.execute("SELECT id, state FROM memory").fetchall())
        self.assertEqual({i for i, state in states.items() if state == "hidden"},
                         {echo, first, repeat, request})
        replacement = self.store.db.execute(
            "SELECT key, text, source_session FROM memory WHERE id=?",
            (result[first]["replacement"],)).fetchone()
        self.assertEqual(tuple(replacement), (
            "send-order-confirmation-emails-postgres-job",
            "send order-confirmation emails through a Postgres job table polled with SELECT ... "
            "FOR UPDATE SKIP LOCKED instead of Redis and BullMQ, because we do not want to run "
            "another service in production.", "claude:two"))
        self.assertTrue({marker, elsewhere, manual} <= {i for i, s in states.items() if s == "active"})
        self.assertEqual(tidy(self.store), [])
        # Undo shows a row again, and later runs leave it alone.
        self.assertEqual(undo(self.store, [request, marker]), [request])
        self.assertEqual(tidy(self.store), [])
        self.assertEqual(self.store.db.execute("SELECT state FROM memory WHERE id=?",
                                               (request,)).fetchone()[0], "active")


if __name__ == "__main__":
    unittest.main()
