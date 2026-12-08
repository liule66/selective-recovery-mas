"""The versioned state of `journal.py` in a SQLite database on disk.

The in-memory journal is enough for one process. A shared environment is a database that
outlives the workflow and that other clients write to, and there the two ways of going back
have different costs:

  snapshot   copy the whole database before the run; restore by copying it back. This is what
             a container or VM checkpoint of the database does. Its cost follows the size of
             the database, it is paid before every run, clean or not, and it takes every
             other client's later writes back with it.
  write log  keep, for each write, the version it created and who wrote it; restore by
             withdrawing the versions of the chosen writers and recomputing only the rows they
             touched. Its cost follows the number of writes being withdrawn.

`SqliteStore` implements the write log, and `snapshot` / `restore_snapshot` the alternative,
over the same tables, so that `experiments/bench_restore.py` can compare them.

Tables: `versions` is the log (one row per write, never deleted), `current` the value a reader
sees, `reads` who read which version.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

from .journal import JournaledEnvironment

SCHEMA = """
CREATE TABLE IF NOT EXISTS versions (
    seq INTEGER PRIMARY KEY, resource TEXT NOT NULL, writer TEXT NOT NULL,
    value TEXT, live INTEGER NOT NULL DEFAULT 1);
CREATE INDEX IF NOT EXISTS versions_resource ON versions (resource, seq);
CREATE INDEX IF NOT EXISTS versions_writer ON versions (writer);
CREATE TABLE IF NOT EXISTS current (
    resource TEXT PRIMARY KEY, value TEXT NOT NULL, seq INTEGER NOT NULL, writer TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reads (
    id INTEGER PRIMARY KEY, actor TEXT NOT NULL, resource TEXT NOT NULL, version INTEGER);
"""


class SqliteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # ---------------- writes and reads ----------------
    def _append(self, writer: str, resource: str, value: str | None) -> int:
        seq = self.db.execute("INSERT INTO versions (resource, writer, value) VALUES (?, ?, ?)",
                              (resource, writer, value)).lastrowid
        self._materialize(resource)
        return seq

    def _materialize(self, resource: str) -> None:
        row = self.db.execute("SELECT value, seq, writer FROM versions WHERE resource = ? AND live = 1 "
                              "ORDER BY seq DESC LIMIT 1", (resource,)).fetchone()
        if row is None or row[0] is None:
            self.db.execute("DELETE FROM current WHERE resource = ?", (resource,))
        else:
            self.db.execute("INSERT INTO current (resource, value, seq, writer) VALUES (?, ?, ?, ?) "
                            "ON CONFLICT (resource) DO UPDATE SET value = excluded.value, "
                            "seq = excluded.seq, writer = excluded.writer", (resource, *row))

    def write(self, writer: str, resource: str, value: str) -> int:
        return self._append(writer, resource, value)

    def delete(self, writer: str, resource: str) -> int:
        return self._append(writer, resource, None)

    def write_many(self, writer: str, items: Iterable[tuple[str, str]]) -> None:
        """Bulk load (existing state of other clients): one version and one current row each."""
        (before,) = self.db.execute("SELECT COALESCE(MAX(seq), 0) FROM versions").fetchone()
        self.db.executemany("INSERT INTO versions (resource, writer, value) VALUES (?, ?, ?)",
                            ((res, writer, value) for res, value in items))
        # Only the rows just written become current: they are the newest version of their keys.
        self.db.execute("INSERT INTO current (resource, value, seq, writer) "
                        "SELECT v.resource, v.value, v.seq, v.writer FROM versions v JOIN "
                        "(SELECT MAX(seq) AS seq FROM versions WHERE seq > ? GROUP BY resource) m ON v.seq = m.seq "
                        "WHERE true ON CONFLICT (resource) DO UPDATE SET value = excluded.value, "
                        "seq = excluded.seq, writer = excluded.writer", (before,))

    def read(self, actor: str, resource: str) -> str | None:
        row = self.db.execute("SELECT value, seq FROM current WHERE resource = ?", (resource,)).fetchone()
        self.db.execute("INSERT INTO reads (actor, resource, version) VALUES (?, ?, ?)",
                        (actor, resource, row[1] if row else None))
        return row[0] if row else None

    def commit(self) -> None:
        self.db.commit()

    # ---------------- restore from the write log ----------------
    def undo(self, writers: Iterable[str]) -> int:
        """Withdraw every live version these writers created and recompute the rows they touched.
        Later writes by anyone else stay. Returns the number of versions withdrawn."""
        writers = list(writers)
        marks = ",".join("?" * len(writers))
        touched = [r[0] for r in self.db.execute(
            f"SELECT DISTINCT resource FROM versions WHERE live = 1 AND writer IN ({marks})", writers)]
        n = self.db.execute(f"UPDATE versions SET live = 0 WHERE live = 1 AND writer IN ({marks})",
                            writers).rowcount
        for resource in touched:
            self._materialize(resource)
        self.db.commit()
        return n

    def readers_of(self, writers: Iterable[str]) -> list[tuple[str, str]]:
        """(actor, resource) for every read that saw a version one of these writers created."""
        writers = list(writers)
        marks = ",".join("?" * len(writers))
        return self.db.execute(
            f"SELECT DISTINCT r.actor, r.resource FROM reads r JOIN versions v ON v.seq = r.version "
            f"WHERE v.writer IN ({marks}) ORDER BY 1, 2", writers).fetchall()

    # ---------------- restore from a snapshot ----------------
    def snapshot(self, path: str | Path) -> int:
        """Copy the whole database. Returns the snapshot's size in bytes."""
        self.db.commit()
        dest = sqlite3.connect(path)
        self.db.backup(dest)
        dest.close()
        return Path(path).stat().st_size

    def restore_snapshot(self, path: str | Path) -> None:
        """Replace the database with a snapshot: every write since, by anyone, is gone."""
        self.db.commit()  # the copy needs the destination idle; what was pending is overwritten
        src = sqlite3.connect(path)
        src.backup(self.db)
        src.close()

    # ---------------- views ----------------
    def state(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT resource, value FROM current"))

    def log_bytes(self, writers: Iterable[str]) -> int:
        """Bytes of log these writers added: their version rows and the reads of them."""
        writers = list(writers)
        marks = ",".join("?" * len(writers))
        (v,) = self.db.execute(
            f"SELECT COALESCE(SUM(16 + LENGTH(resource) + LENGTH(writer) + COALESCE(LENGTH(value), 0)), 0) "
            f"FROM versions WHERE writer IN ({marks})", writers).fetchone()
        (r,) = self.db.execute(
            f"SELECT COALESCE(SUM(16 + LENGTH(actor) + LENGTH(resource)), 0) FROM reads "
            f"WHERE actor IN ({marks})", writers).fetchone()
        return v + r

    def size_bytes(self) -> int:
        self.db.commit()
        (pages,) = self.db.execute("PRAGMA page_count").fetchone()
        (size,) = self.db.execute("PRAGMA page_size").fetchone()
        return pages * size

    @classmethod
    def from_env(cls, env: JournaledEnvironment, path: str | Path) -> "SqliteStore":
        """Load a journaled environment's version chains and reads, keeping sequence numbers."""
        store = cls(path)
        rows = sorted((v.seq, res, v.writer, v.value, int(v.live))
                      for res, chain in env.versions.items() for v in chain)
        store.db.executemany("INSERT INTO versions (seq, resource, writer, value, live) VALUES (?, ?, ?, ?, ?)", rows)
        store.db.executemany("INSERT INTO reads (actor, resource, version) VALUES (?, ?, ?)",
                             ((e.actor, e.resource, e.version) for e in env.journal if e.op == "read"))
        for resource in env.versions:
            store._materialize(resource)
        store.db.commit()
        return store
