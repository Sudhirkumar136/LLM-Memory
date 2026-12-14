"""Read completed JSONL records and atomically commit memory and progress."""

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .models import HASH_KEY, ModelError, prose_lines, redact, rules, same_claim, statements, text_key
from .store import now

LOG = logging.getLogger(__name__)
MAX_LINE = 1024 * 1024
MAX_MESSAGES = 8
MAX_TEXT = 1800
SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
CONTROL_TEXT = re.compile(
    r"<\s*(?:environment_context|system-reminder|user_instructions|local_memory"
    r"|command-(?:name|message|args)|local-command-(?:stdout|stderr|caveat)"
    r"|task-notification|bash-(?:input|stdout|stderr))"
    r"(?:\s|>)|^# AGENTS\.md instructions|^\[external_agent_tool_(?:call|result)",
    re.MULTILINE | re.IGNORECASE,
)


def object_dict(value):
    return value if isinstance(value, dict) else {}


def read_record(stream):
    """Leave incomplete records pending, including oversized records."""
    raw = stream.readline(MAX_LINE + 1)
    if not raw:
        return None
    if len(raw) > MAX_LINE:
        while raw and not raw.endswith(b"\n"):
            raw = stream.readline(MAX_LINE + 1)
        return {} if raw else None
    if not raw.endswith(b"\n"):
        return None
    try:
        return object_dict(json.loads(raw))
    except (ValueError, RecursionError):
        return {}


def anchor(stream, offset):
    start = max(0, offset - 256)
    stream.seek(start)
    return hashlib.sha256(stream.read(offset - start)).hexdigest()


def parse(record, agent, cwd, session):
    kind = record.get("type")
    if agent == "claude":
        if kind not in ("user", "assistant") or record.get("isSidechain"):
            return cwd, session, None, ""
        cwd, session = record.get("cwd") or cwd, record.get("sessionId") or session
        message = object_dict(record.get("message"))
        role = message.get("role")
        if role != kind or record.get("isMeta"):
            return cwd, session, None, ""
        allowed = ("text",)
    else:
        payload = object_dict(record.get("payload"))
        if kind == "session_meta":
            meta = object_dict(payload.get("meta")) or payload
            return meta.get("cwd", ""), meta.get("id", ""), None, ""
        if kind == "turn_context":
            # Codex records the working directory for every turn.
            return payload.get("cwd") or cwd, session, None, ""
        if kind == "event_msg" and payload.get("type") == "thread_settings_applied":
            settings = object_dict(payload.get("thread_settings"))
            return settings.get("cwd") or cwd, session, None, ""
        if kind == "event_msg":
            role = {"user_message": "user", "agent_message": "assistant"}.get(payload.get("type"))
            text = payload.get("message")
            return cwd, session, role, text if isinstance(text, str) else ""
        message = object_dict(payload.get("item")) or payload
        if kind != "response_item" or message.get("type") != "message":
            return cwd, session, None, ""
        role = message.get("role")
        if role == "user" and message.get("phase") == "commentary":
            return cwd, session, None, ""
        allowed = ("input_text",) if role == "user" else ("output_text",)
    content = message.get("content")
    if isinstance(content, str):
        return cwd, session, role, content
    if isinstance(content, list):
        values = [block["text"] for block in content if isinstance(block, dict)
                  and block.get("type") in allowed and isinstance(block.get("text"), str)]
        return cwd, session, role, "\n".join(values)
    return cwd, session, role, ""


def observed_time(value, fallback):
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo:
                return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
        except (ValueError, OverflowError):
            pass
    return fallback


# A tool call to this memory server. The answer that follows repeats stored
# memories, so it must not be captured as new ones.
RECALL_TOOL = re.compile(r"(?:^|__)memory_(?:search|recover)$")
RECALL_CODE = re.compile(r"__memory_(?:search|recover)\s*\(")


def calls_memory(record, agent):
    """True only for an actual call to memory_search or memory_recover. Tool
    listings, attachments and request metadata also name the tools; they are
    not calls."""
    if agent == "claude":
        content = object_dict(record.get("message")).get("content")
        return record.get("type") == "assistant" and isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "tool_use"
            and isinstance(block.get("name"), str) and RECALL_TOOL.search(block["name"])
            for block in content)
    payload = object_dict(record.get("payload"))
    if record.get("type") == "event_msg":
        item = object_dict(payload.get("item"))
        return (payload.get("type") in ("item_started", "item_completed")
                and item.get("type") == "McpToolCall"
                and isinstance(item.get("tool"), str) and bool(RECALL_TOOL.search(item["tool"])))
    if record.get("type") == "response_item" and payload.get("type") in (
            "function_call", "custom_tool_call", "mcp_tool_call"):
        name = payload.get("name")
        if isinstance(name, str) and RECALL_TOOL.search(name):
            return True
        code = payload.get("input") or payload.get("arguments")
        return isinstance(code, str) and bool(RECALL_CODE.search(code))
    return False


def narration(record):
    """Text the agent writes while it works, before its answer: Codex marks it
    phase 'commentary'; Claude Code text that leads into a tool call carries
    stop_reason 'tool_use' (a final answer has 'end_turn')."""
    if record.get("type") == "assistant":
        return object_dict(record.get("message")).get("stop_reason") == "tool_use"
    payload = object_dict(record.get("payload"))
    item = object_dict(payload.get("item")) or payload
    return "commentary" in (payload.get("phase"), item.get("phase"))


def next_recall(recall, record, agent, role, clean):
    """Whether the agent is answering from memory after this record."""
    if clean and role == "user":
        return False  # a new prompt starts a new turn
    return recall or calls_memory(record, agent)


def transcript_messages(path, agent):
    """Byte offset -> {role, text, echo, control} for each text message, where
    echo marks an answer from memory or progress narration."""
    found, recall, cwd, session = {}, False, "", ""
    with path.open("rb") as stream:
        while True:
            byte_offset = stream.tell()
            record = read_record(stream)
            if record is None:
                return found
            cwd, session, role, text = parse(record, agent, cwd, session)
            text = text if isinstance(text, str) else ""
            control = bool(CONTROL_TEXT.search(text))
            clean = text.strip() if not control else ""
            recall = next_recall(recall, record, agent, role, clean)
            if role in ("user", "assistant") and text.strip():
                found[byte_offset] = {
                    "role": role, "text": redact(text.strip()), "control": control,
                    "echo": bool(clean) and role == "assistant" and (recall or narration(record)),
                }


KEPT = "CREATE TABLE IF NOT EXISTS tidy_kept(memory_id INTEGER PRIMARY KEY)"


def tidy(store, apply=True):
    """Hide stored memories that the current capture rules would not store:
    repeats within one conversation, answers built from memory, and requests.
    A memory with a request after the statement ("... Please just acknowledge
    this.") is hidden and replaced by the statement alone. Rows are hidden
    (state 'hidden'), never deleted; manual entries and rows restored with
    undo() are left alone."""
    if apply:
        store.db.execute(KEPT)
    restored = store.db.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='tidy_kept'").fetchone()
    rows = store.db.execute(
        f"""SELECT id, project, session, kind, key, text, agent, source_session, source,
                   byte_offset, observed_at
            FROM memory m WHERE state='active' AND agent!='manual'
            {"AND NOT EXISTS (SELECT 1 FROM tidy_kept WHERE memory_id=m.id)" if restored else ""}
            ORDER BY id"""
    ).fetchall()
    hidden, kept, transcripts, replacements = [], {}, {}, []
    for row in rows:
        reason = None
        source = (row["source"], row["agent"])
        if source not in transcripts:
            path = Path(row["source"])
            try:
                transcripts[source] = (transcript_messages(path, row["agent"])
                                       if path.is_file() and not path.is_symlink() else {})
            except OSError:
                transcripts[source] = {}
        group = (row["project"], row["session"], row["source_session"])
        message = transcripts[source].get(row["byte_offset"])
        explicit = message is not None and any(
            " ".join(quote.split()) == row["text"]
            for _, _, _, quote, _ in rules([{"role": message["role"], "text": message["text"]}]))
        parts = [part for line in prose_lines(row["text"]) for part in statements(line)]
        statement = " ".join(parts)
        if message is not None and message["control"]:
            reason = "slash command or system notification"
        elif message is not None and message["echo"] and not explicit:
            reason = "answer from memory or progress narration"
        elif (message is not None and message["role"] != "user" and not explicit
              and row["kind"] != "failure"
              and not (row["kind"] == "task" and row["state"] == "done")):
            reason = "model pick from an agent reply"
        elif not parts and not explicit:
            reason = "request, question or pasted terminal output"
        elif row["kind"] != "task" and any(same_claim(earlier["text"], statement, loose=True)
                                           for earlier in kept.get(group, [])):
            reason = "repeat in one conversation"
        elif row["kind"] != "task" and " ".join(statement.split()) != row["text"]:
            reason = "request after the statement"
            replacements.append((row, statement))
        if reason:
            item = {"id": row["id"], "reason": reason, "text": row["text"]}
            if reason == "request after the statement":
                item["kept_text"] = statement
            hidden.append(item)
        if not reason or reason == "request after the statement":
            if row["kind"] != "task":
                kept.setdefault(group, []).append({"text": statement})
    if apply and hidden:
        by_id = {item["id"]: item for item in hidden}
        with store.transaction():
            store.db.executemany("UPDATE memory SET state='hidden' WHERE id=? AND state='active'",
                                 [(item["id"],) for item in hidden])
            for row, statement in replacements:
                key = text_key(statement) if HASH_KEY.fullmatch(row["key"]) else row["key"]
                by_id[row["id"]]["replacement"] = store.record(
                    row["project"] or None, row["session"] or None, row["kind"], key, statement,
                    row["agent"], row["source_session"], row["source"], row["byte_offset"],
                    row["observed_at"])
    return hidden


def undo(store, ids):
    """Show hidden memories again and keep later tidy runs from hiding them."""
    store.db.execute(KEPT)
    restored = []
    with store.transaction():
        for identifier in ids:
            if store.db.execute("UPDATE memory SET state='active' WHERE id=? AND state='hidden'",
                                (identifier,)).rowcount:
                store.db.execute("INSERT OR IGNORE INTO tidy_kept VALUES (?)", (identifier,))
                restored.append(identifier)
    return restored


TIMEOUTS = {}  # (transcript, batch start) -> consecutive model timeouts
MAX_TIMEOUTS = 2

ALL_PROJECTS = "*"  # cursor key: one reader per transcript serves every project


def starting_cursor(store, source):
    """The cursor to resume from; adopts a pre-upgrade per-project cursor once."""
    current = store.cursor(source, ALL_PROJECTS)
    if current is not None:
        return current, current
    legacy = store.db.execute(
        "SELECT * FROM cursor WHERE source=? AND project!=? ORDER BY offset DESC LIMIT 1",
        (source, ALL_PROJECTS),
    ).fetchone()
    return None, legacy


def ingest(store, path, agent, scope, extract, seen=None):
    """Consume at most one batch. Each line is filed under the project of its own
    working directory, so a session that moves between projects feeds all of them.
    A batch never mixes projects. Return progress even if it yielded no memories."""
    if path.is_symlink() or not path.is_file():
        return 0
    source = str(path.resolve())
    previous, resume = starting_cursor(store, source)
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        identity = f"{agent}:{info.st_dev}:{info.st_ino}"
        offset, cwd, session = 0, "", ""
        if (resume and resume["identity"] == identity and resume["offset"] <= info.st_size
                and anchor(stream, resume["offset"]) == resume["anchor"]):
            offset, cwd, session = resume["offset"], resume["cwd"], resume["session"]
        recall = bool(resume["recall"]) if offset and "recall" in resume.keys() else False
        start = offset
        stream.seek(offset)
        messages = []
        fallback = now()
        projects = {}
        for _ in range(128):
            byte_offset = stream.tell()
            record = read_record(stream)
            if record is None:
                break
            next_cwd, next_session, role, text = parse(record, agent, cwd, session)
            next_cwd = next_cwd if isinstance(next_cwd, str) else ""
            next_session = next_session if isinstance(next_session, str) else ""
            project = None
            if os.path.isabs(next_cwd):
                if next_cwd not in projects:
                    projects[next_cwd] = scope.resolve(next_cwd)
                project = projects[next_cwd]
            clean = ""
            if (project is not None and role in ("user", "assistant") and text.strip()
                    and SESSION_ID.fullmatch(next_session) and not CONTROL_TEXT.search(text)):
                clean = redact(text).strip()
            if clean and messages and messages[-1]["project"] != project:
                break  # leave this line for the next batch, which belongs to its project
            offset, cwd, session = stream.tell(), next_cwd, next_session
            recall = next_recall(recall, record, agent, role, clean)
            if clean:
                messages.append({"role": role, "text": clean[:MAX_TEXT], "offset": byte_offset,
                                 "project": project, "session": f"{agent}:{session}",
                                 "time": observed_time(record.get("timestamp"), fallback),
                                 # Progress lines ("I'll look up ...") are
                                 # narration, not decisions.
                                 "recall": role == "assistant" and (recall or narration(record))})
                if len(messages) >= MAX_MESSAGES:
                    break
        if offset == start:
            return 0
        boundary = anchor(stream, offset)

    try:
        candidates = extract(messages) if messages else []
    except ModelError as error:
        # The same batch takes the same time on every retry. If the model keeps
        # timing out on it, capture it with the rules so it cannot block the
        # transcript forever. Other errors (Ollama down) keep retrying.
        attempt = (source, start)
        TIMEOUTS[attempt] = TIMEOUTS.get(attempt, 0) + 1 if error.timed_out else 0
        if TIMEOUTS[attempt] < MAX_TIMEOUTS:
            raise
        LOG.warning("model timed out %d times on one batch; using marker rules for it",
                    MAX_TIMEOUTS)
        candidates = rules(messages)
    TIMEOUTS.pop((source, start), None)
    if any(message["recall"] for message in messages):
        # In a reply built from recalled memories, or in progress narration,
        # keep only explicit markers.
        explicit = {candidate[:4] for candidate in rules(messages)}
        candidates = [candidate for candidate in candidates
                      if not messages[candidate[0]]["recall"] or candidate[:4] in explicit]
    with store.transaction():
        # Two pollers may read the same batch. Only the first can advance this cursor.
        if store.cursor(source, ALL_PROJECTS) != previous:
            return 0
        for message in messages:
            store.checkpoint(message["project"], message["session"], agent, source,
                             message["offset"], message["time"], message["role"], message["text"])
        for index, kind, key, text, done in sorted(candidates, key=lambda candidate: candidate[0]):
            if not key.strip() or not text.strip():
                continue
            message = messages[index]
            store.record(message["project"], None, kind, key, text, agent, message["session"],
                         source, message["offset"], message["time"], done)
        store.db.execute(
            """INSERT INTO cursor VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(source,project) DO UPDATE SET
               identity=excluded.identity, offset=excluded.offset, anchor=excluded.anchor,
               session=excluded.session, cwd=excluded.cwd, recall=excluded.recall""",
            (source, ALL_PROJECTS, identity, offset, boundary, session, cwd, int(recall)),
        )
    if seen is not None:
        for project in sorted({p for p in projects.values() if p} - seen):
            seen.add(project)
            print(f"[llm-memory] found project {project}", flush=True)
    return offset - start


def scan(store, scope, roots, extract, seen=None):
    """One batch from every transcript. A model error on one transcript does not
    stop the others; it is raised only if nothing else moved."""
    progressed, failure = 0, None
    for agent, root in roots:
        pattern = "*/*.jsonl" if agent == "claude" else "**/rollout-*.jsonl"
        for path in sorted(root.glob(pattern)):
            try:
                progressed += ingest(store, path, agent, scope, extract, seen)
            except OSError as error:
                LOG.warning("transcript read failed (%s)", error.__class__.__name__)
            except ModelError as error:
                failure = failure or error
    if failure and not progressed:
        raise failure
    if failure:
        LOG.warning("capture will retry a batch: %s", failure)
    return progressed


class RecentModel:
    """Use the model for recent lines and the marker rules for older history.

    On a first install the watcher reads every past transcript. With Ollama on
    the CPU that can take many hours, so lines older than the window are
    captured with the fast rules instead."""

    def __init__(self, extract, days):
        self.extract, self.days = extract, days
        self.cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
            timespec="microseconds")

    def __call__(self, messages):
        if self.days >= 0 and all(message["time"] < self.cutoff for message in messages):
            return rules(messages)
        return self.extract(messages)


def monitor(store, scope, roots, extract, embedder, interval, once):
    seen = set()
    while True:
        try:
            progressed = scan(store, scope, roots, extract, seen)
        except (ModelError, sqlite3.OperationalError) as error:
            # The cursor for a failed batch is still at that batch's start.
            if once:
                raise
            LOG.warning("capture will retry: %s", error)
            time.sleep(interval)
            continue
        if embedder:
            try:
                indexed = store.index(embedder.identity(), embedder.embed)
            except (ModelError, ValueError, sqlite3.OperationalError) as error:
                if once:
                    raise
                LOG.warning("embeddings will retry: %s", error)
                indexed = 0
        else:
            indexed = 0
        if progressed or indexed:
            if not once:
                time.sleep(0.1)
            continue
        if once:
            return
        time.sleep(interval)
