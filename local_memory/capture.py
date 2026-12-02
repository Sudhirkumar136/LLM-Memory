"""Read completed JSONL records and atomically commit memory and progress."""

import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from .models import ModelError, redact
from .store import now

LOG = logging.getLogger(__name__)
MAX_LINE = 1024 * 1024
MAX_MESSAGES = 8
MAX_TEXT = 1800
SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
CONTROL_TEXT = re.compile(
    r"<\s*(?:environment_context|system-reminder|user_instructions|local_memory)"
    r"(?:\s|>)|^# AGENTS\.md instructions", re.MULTILINE | re.IGNORECASE,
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


def ingest(store, path, agent, project, extract):
    """Consume at most one batch. Return progress even if it yielded no memories."""
    if path.is_symlink() or not path.is_file():
        return 0
    source = str(path.resolve())
    previous = store.cursor(source, project)
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        identity = f"{agent}:{info.st_dev}:{info.st_ino}"
        offset, cwd, session = 0, "", ""
        if (previous and previous["identity"] == identity and previous["offset"] <= info.st_size
                and anchor(stream, previous["offset"]) == previous["anchor"]):
            offset, cwd, session = previous["offset"], previous["cwd"], previous["session"]
        start = offset
        owned = bool(start)
        stream.seek(offset)
        messages = []
        fallback = now()
        project_cache = {}
        for _ in range(128):
            byte_offset = stream.tell()
            record = read_record(stream)
            if record is None:
                break
            offset = stream.tell()
            cwd, session, role, text = parse(record, agent, cwd, session)
            cwd = cwd if isinstance(cwd, str) else ""
            session = session if isinstance(session, str) else ""
            if not os.path.isabs(cwd):
                continue
            if cwd not in project_cache:
                project_cache[cwd] = str(Path(cwd).resolve())
            same_project = project_cache[cwd] == project
            if not owned:
                if not same_project:
                    return 0
                owned = True
            if (not same_project or role not in ("user", "assistant") or not text.strip()
                    or not SESSION_ID.fullmatch(session) or CONTROL_TEXT.search(text)):
                continue
            clean = redact(text).strip()
            if not clean:
                continue
            messages.append({"role": role, "text": clean[:MAX_TEXT], "offset": byte_offset,
                             "session": f"{agent}:{session}",
                             "time": observed_time(record.get("timestamp"), fallback)})
            if len(messages) >= MAX_MESSAGES:
                break
        if offset == start or not owned:
            return 0
        boundary = anchor(stream, offset)

    candidates = extract(messages) if messages else []
    with store.transaction():
        # Two pollers may read the same batch. Only the first can advance this cursor.
        if store.cursor(source, project) != previous:
            return 0
        for message in messages:
            store.checkpoint(project, message["session"], agent, source, message["offset"],
                             message["time"], message["role"], message["text"])
        for index, kind, key, text, done in sorted(candidates, key=lambda candidate: candidate[0]):
            if not key.strip() or not text.strip():
                continue
            message = messages[index]
            store.record(project, None, kind, key, text, agent, message["session"],
                         source, message["offset"], message["time"], done)
        store.db.execute(
            """INSERT INTO cursor VALUES(?,?,?,?,?,?,?) ON CONFLICT(source,project) DO UPDATE SET
               identity=excluded.identity, offset=excluded.offset, anchor=excluded.anchor,
               session=excluded.session, cwd=excluded.cwd""",
            (source, project, identity, offset, boundary, session, cwd if cwd in project_cache
             and project_cache[cwd] == project else ""),
        )
    return offset - start


def scan(store, project, roots, extract):
    progressed = 0
    for agent, root in roots:
        pattern = "*/*.jsonl" if agent == "claude" else "**/rollout-*.jsonl"
        for path in sorted(root.glob(pattern)):
            try:
                progressed += ingest(store, path, agent, project, extract)
            except OSError as error:
                LOG.warning("transcript read failed (%s)", error.__class__.__name__)
    return progressed


def monitor(store, project, roots, extract, embedder, interval, once):
    while True:
        try:
            progressed = scan(store, project, roots, extract)
        except (ModelError, sqlite3.OperationalError) as error:
            # The cursor for a failed batch is still at that batch's start.
            if once:
                raise
            LOG.warning("capture will retry: %s", error)
            time.sleep(interval)
            continue
        if embedder:
            try:
                indexed = store.index(embedder.identity(), embedder.embed, project=project)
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
