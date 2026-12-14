"""The local database, scope checks, and retrieval."""

import array
import math
import os
import re
import sqlite3
import stat
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .models import redact, same_claim

SCHEMA_VERSION = 2
SCHEMA = """
CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL, session TEXT NOT NULL,
    kind TEXT NOT NULL, key TEXT NOT NULL,
    text TEXT NOT NULL, fingerprint TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'active',
    agent TEXT NOT NULL, source_session TEXT NOT NULL, source TEXT NOT NULL,
    byte_offset INTEGER NOT NULL, observed_at TEXT NOT NULL,
    UNIQUE(project, session, kind, key, fingerprint)
);
CREATE INDEX IF NOT EXISTS memory_scope ON memory(project, session, kind, state, key);
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(text, key);
CREATE TABLE IF NOT EXISTS cursor (
    source TEXT NOT NULL, project TEXT NOT NULL,
    identity TEXT NOT NULL, offset INTEGER NOT NULL,
    anchor TEXT NOT NULL, session TEXT NOT NULL, cwd TEXT NOT NULL,
    recall INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(source, project)
);
CREATE TABLE IF NOT EXISTS checkpoint (
    project TEXT NOT NULL, session TEXT NOT NULL, agent TEXT NOT NULL,
    source TEXT NOT NULL, byte_offset INTEGER NOT NULL, observed_at TEXT NOT NULL,
    prompt TEXT NOT NULL, reply TEXT NOT NULL,
    PRIMARY KEY(project, session)
);
CREATE INDEX IF NOT EXISTS checkpoint_recent ON checkpoint(project, observed_at DESC);
CREATE TABLE IF NOT EXISTS embedding (
    memory_id INTEGER NOT NULL REFERENCES memory(id), model TEXT NOT NULL,
    vector BLOB NOT NULL, PRIMARY KEY(memory_id, model)
);
"""
VISIBLE = """
    ((m.project = :project AND (m.session = '' OR m.session = :session))
     OR (:user_scope AND m.project = ''))
    AND m.state = 'active'
"""
FIELDS = """
    m.id, m.kind, m.key, m.text, m.project, m.session,
    m.agent, m.source_session, m.source, m.byte_offset, m.observed_at,
    EXISTS (
        SELECT 1 FROM memory AS peer
        WHERE peer.project = m.project AND peer.session = m.session
          AND peer.kind = m.kind AND peer.key = m.key AND peer.id != m.id
          AND peer.state = 'active'
    ) AS conflict
"""
KINDS = {"decision", "preference", "task", "note", "failure"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def unit(values):
    try:
        norm = math.sqrt(sum(value * value for value in values))
        if norm and math.isfinite(norm):
            return array.array("f", (value / norm for value in values))
    except (TypeError, OverflowError):
        pass
    raise ValueError("embedding must be a finite, nonzero vector")


class Store:
    def __init__(self, path):
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise ValueError("database must be a private regular file (chmod 600)")
        finally:
            os.close(fd)
        self.db = sqlite3.connect(path, timeout=5, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            self.initialize()
        except (sqlite3.Error, ValueError):
            self.db.close()
            raise

    def initialize(self):
        deadline = time.monotonic() + 5
        while True:
            try:
                version = self.db.execute("PRAGMA user_version").fetchone()[0]
                if version == SCHEMA_VERSION:
                    return
                if version == 1:
                    # Version 2 remembers, per transcript, whether the agent is
                    # answering from memory, so that answer is not stored again.
                    # The watcher and an MCP server can open the file at once:
                    # check the version again while holding the write lock.
                    self.db.execute("BEGIN IMMEDIATE")
                    if self.db.execute("PRAGMA user_version").fetchone()[0] == 1:
                        self.db.execute(
                            "ALTER TABLE cursor ADD COLUMN recall INTEGER NOT NULL DEFAULT 0")
                        self.db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    self.db.execute("COMMIT")
                    return
                if version != 0:
                    raise ValueError("database schema version is unsupported")
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.executescript(
                    "BEGIN IMMEDIATE;\n" + SCHEMA + f"\nPRAGMA user_version={SCHEMA_VERSION};\nCOMMIT;"
                )
                return
            except sqlite3.OperationalError as error:
                self.db.rollback()
                # A competing connection can hold the journal-mode upgrade lock.
                if "locked" not in str(error) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.025)

    def close(self):
        self.db.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def add(self, project, session, kind, key, text, done=False):
        with self.transaction():
            return self.record(project, session, kind, key, text, "manual", "", "", 0, now(), done)

    def record(self, project, session, kind, key, text, agent, source_session,
               source, byte_offset, observed_at, done=False):
        if kind not in KINDS:
            raise ValueError("unknown memory kind")
        if done and kind != "task":
            raise ValueError("only tasks can be marked done")
        if not project and (kind != "preference" or session):
            raise ValueError("user scope is reserved for shared preferences")
        text = redact(" ".join(text.split()))
        key = redact(" ".join(key.casefold().split()))
        if not text or len(text) > 800 or not key or len(key) > 100:
            raise ValueError("memory needs a key of 1–100 and text of 1–800 characters")
        group = (project or "", session or "", kind, key)
        fingerprint = text.casefold()
        state = "done" if done else "active"

        if kind == "task":
            # A task has one current state. Replaying an older source cannot reopen it.
            item = self.db.execute(
                """SELECT id, observed_at, source, byte_offset FROM memory
                   WHERE project=? AND session=? AND kind=? AND key=?""", group
            ).fetchone()
            if item:
                if (observed_at, source, byte_offset) > tuple(item)[1:]:
                    self.db.execute(
                        """UPDATE memory SET text=?, fingerprint=?, state=?, agent=?,
                           source_session=?, source=?, byte_offset=?, observed_at=? WHERE id=?""",
                        (text, fingerprint, state, agent, source_session, source,
                         byte_offset, observed_at, item["id"]),
                    )
                    self.db.execute("DELETE FROM embedding WHERE memory_id=?", (item["id"],))
                    self.db.execute("DELETE FROM memory_fts WHERE rowid=?", (item["id"],))
                    self.db.execute(
                        "INSERT INTO memory_fts(rowid,text,key) VALUES (?,?,?)",
                        (item["id"], text, key),
                    )
                return item["id"]

        if agent != "manual" and source_session and kind != "task":
            # One conversation often states a choice twice, for example a user line
            # and the reply that confirms it. Keep the first wording.
            # Any non-task kind: the reply may file the user's decision as a note.
            for earlier in self.db.execute(
                """SELECT id, text FROM memory WHERE project=? AND session=? AND kind!='task'
                   AND source_session=? AND state='active' ORDER BY id""",
                (*group[:2], source_session),
            ):
                if same_claim(earlier["text"], text, loose=True):
                    return earlier["id"]

        added = self.db.execute(
            """INSERT INTO memory(project,session,kind,key,text,fingerprint,state,agent,
                   source_session,source,byte_offset,observed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(project,session,kind,key,fingerprint) DO NOTHING""",
            (*group, text, fingerprint, state, agent, source_session, source,
             byte_offset, observed_at),
        )
        if added.rowcount:
            self.db.execute("INSERT INTO memory_fts(rowid,text,key) VALUES (?,?,?)",
                            (added.lastrowid, text, key))
            return added.lastrowid
        return self.db.execute(
            """SELECT id FROM memory
               WHERE project=? AND session=? AND kind=? AND key=? AND fingerprint=?""",
            (*group, fingerprint),
        ).fetchone()[0]

    def resolve(self, chosen):
        with self.transaction():
            row = self.db.execute(
                "SELECT project,session,kind,key FROM memory WHERE id=? AND state='active'",
                (chosen,),
            ).fetchone()
            if row is None or row["kind"] == "task":
                raise ValueError("choose an active non-task memory ID")
            return self.db.execute(
                """UPDATE memory SET state='superseded'
                   WHERE project=? AND session=? AND kind=? AND key=? AND id!=?
                     AND state='active'""", (*row, chosen),
            ).rowcount

    def cursor(self, source, project):
        return self.db.execute("SELECT * FROM cursor WHERE source=? AND project=?",
                               (source, project)).fetchone()

    def checkpoint(self, project, session, agent, source, offset, observed_at, role, text):
        self.db.execute(
            """INSERT INTO checkpoint VALUES(:project,:session,:agent,:source,:offset,:observed_at,:prompt,:reply)
               ON CONFLICT(project,session) DO UPDATE SET
                 source=excluded.source, byte_offset=excluded.byte_offset,
                 observed_at=excluded.observed_at,
                 prompt=CASE WHEN :role='user' THEN excluded.prompt ELSE checkpoint.prompt END,
                 reply=excluded.reply
               WHERE (excluded.observed_at, excluded.source, excluded.byte_offset)
                   > (checkpoint.observed_at, checkpoint.source, checkpoint.byte_offset)""",
            {"project": project, "session": session, "agent": agent, "source": source,
             "offset": offset, "observed_at": observed_at, "role": role,
             "prompt": text if role == "user" else "",
             "reply": text if role == "assistant" else ""},
        )

    def collapse(self, rows, limit):
        """Fold restatements of one choice into the first (best-ranked) row.

        Hidden rows stay stored and are listed under "duplicates" so nothing
        becomes unreachable. Rows with the same key and different text are left
        alone when they disagree, because that is a conflict to show."""
        kept = []
        for row in rows:
            for hit, keeper in kept:
                if ("task" not in (keeper["kind"], row["kind"])
                        and keeper["project"] == row["project"]
                        and keeper["session"] == row["session"]
                        and same_claim(keeper["text"], row["text"])):
                    hit["duplicates"].append(row["id"])
                    break
            else:
                if len(kept) < limit:
                    kept.append(({**self.present(row), "duplicates": []}, row))
        for hit, row in kept:
            if hit["conflict"]:
                # A peer with the same key that says the same thing is not a conflict.
                peers = self.db.execute(
                    """SELECT text FROM memory WHERE project=? AND session=? AND kind=?
                       AND key=? AND id!=? AND state='active'""",
                    (row["project"], row["session"], row["kind"], row["key"], row["id"]),
                )
                hit["conflict"] = any(not same_claim(row["text"], peer["text"]) for peer in peers)
        return [hit for hit, _ in kept]

    @staticmethod
    def present(row):
        hit = dict(row)
        hit["scope"] = "session" if hit.pop("session") else "project" if hit["project"] else "user"
        hit.pop("project")
        hit["conflict"] = bool(hit["conflict"])
        return hit

    def recover(self, project, session=None, latest=False, user_scope=False, limit=8):
        params = {"project": project, "session": session or "", "user_scope": user_scope,
                  "limit": limit}
        grouped = {}
        for label, kind in (("open_tasks", "task"), ("decisions", "decision"),
                            ("preferences", "preference")):
            rows = self.db.execute(
                f"""SELECT {FIELDS} FROM memory m WHERE {VISIBLE} AND m.kind=:kind
                    ORDER BY m.observed_at DESC, m.id DESC LIMIT :limit""",
                {**params, "kind": kind, "limit": limit * 4},
            )
            grouped[label] = self.collapse(rows, limit)
        checkpoint = None
        if session or latest:
            checkpoint = self.db.execute(
                """SELECT session,agent,source,byte_offset,observed_at,prompt,reply
                   FROM checkpoint WHERE project=:project AND (:session='' OR session=:session)
                   ORDER BY observed_at DESC, session LIMIT 1""", params,
            ).fetchone()
        return {**grouped, "checkpoint": dict(checkpoint) if checkpoint else None}

    def index(self, model, embed, limit=32, project=None):
        rows = self.db.execute(
            """SELECT m.id,m.text FROM memory m WHERE m.state='active'
               AND (? IS NULL OR m.project=? OR m.project='')
               AND NOT EXISTS (
                   SELECT 1 FROM embedding e WHERE e.memory_id=m.id AND e.model=?
               ) ORDER BY m.id LIMIT ?""", (project, project, model, limit),
        ).fetchall()
        if not rows:
            return 0
        vectors = embed([row["text"] for row in rows])
        if len(vectors) != len(rows):
            raise ValueError("unexpected embedding count")
        with self.transaction():
            for row, vector in zip(rows, vectors):
                self.db.execute(
                    """INSERT OR IGNORE INTO embedding
                       SELECT id,?,? FROM memory WHERE id=? AND text=? AND state='active'""",
                    (model, unit(vector).tobytes(), row["id"], row["text"]),
                )
        return len(rows)

    def search(self, project, query, session=None, user_scope=False, limit=8, semantic=None):
        params = {"project": project, "session": session or "", "user_scope": user_scope,
                  "candidates": max(20, limit * 4)}
        tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", query)))[:32]
        scores = {}
        if tokens:
            match = " OR ".join(f'"{token}"' for token in tokens)
            lexical = self.db.execute(
                f"""SELECT m.id FROM memory_fts JOIN memory m ON m.id=memory_fts.rowid
                    WHERE memory_fts MATCH :match AND {VISIBLE}
                    ORDER BY bm25(memory_fts), m.id DESC LIMIT :candidates""",
                {**params, "match": match},
            )
            for rank, row in enumerate(lexical, start=1):
                scores[row["id"]] = 1 / (60 + rank)
        if semantic:
            model, values = semantic
            vector = unit(values)
            rows = self.db.execute(
                f"""SELECT m.id,e.vector FROM embedding e JOIN memory m ON m.id=e.memory_id
                    WHERE e.model=:model AND {VISIBLE}""", {**params, "model": model},
            )
            similar = []
            for row in rows:
                candidate = array.array("f", row["vector"])
                if len(vector) == len(candidate):
                    score = sum(x * y for x, y in zip(vector, candidate))
                    if score >= 0.40:
                        similar.append((score, row["id"]))
            for rank, (_, identifier) in enumerate(
                sorted(similar, reverse=True)[:params["candidates"]], start=1
            ):
                scores[identifier] = scores.get(identifier, 0) + 1 / (60 + rank)
        ordered = sorted(scores, key=lambda identifier: (-scores[identifier], -identifier))
        rows = []
        for identifier in ordered[:limit * 4]:
            row = self.db.execute(
                f"SELECT {FIELDS} FROM memory m WHERE m.id=:id AND {VISIBLE}",
                {**params, "id": identifier},
            ).fetchone()
            if row:
                rows.append(row)
        return self.collapse(rows, limit)
