from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path


TERMINAL = {"completed", "failed", "cancelled"}


class BatchConflict(ValueError):
    pass


class BatchNotFound(KeyError):
    pass


class BatchStore:
    """One process owns this SQLite queue on a supported persistent filesystem."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.connection: sqlite3.Connection | None = None
        self.owner_file = None

    def open(self) -> None:
        with self.lock:
            if self.connection is not None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            owner = self.path.with_suffix(self.path.suffix + ".lock").open("a+b")
            try:
                owner.seek(0)
                if not owner.read(1):
                    owner.write(b"1")
                    owner.flush()
                owner.seek(0)
                import os
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(owner.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                owner.close()
                raise RuntimeError("Another worker process already owns this batch database; run one worker per data directory") from error
            self.owner_file = owner
            self.connection = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
            self.connection.row_factory = sqlite3.Row
            # Avoid WAL's shared-memory/mmap requirements. Network filesystems
            # still need verified SQLite lock/fsync semantics; this is not a
            # distributed database or a guarantee about provider NFS volumes.
            self.connection.execute("PRAGMA journal_mode=DELETE")
            self.connection.execute("PRAGMA synchronous=FULL")
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS batches (
                    batch_id TEXT PRIMARY KEY, request_hash TEXT NOT NULL,
                    payload TEXT NOT NULL, status TEXT NOT NULL, error TEXT,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    model_version TEXT NOT NULL, policy_version TEXT NOT NULL,
                    engine_mode TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS results (
                    batch_id TEXT NOT NULL, image_url TEXT NOT NULL,
                    payload TEXT NOT NULL, PRIMARY KEY(batch_id, image_url)
                );
                CREATE TABLE IF NOT EXISTS decision_cache (
                    image_url TEXT NOT NULL, model_version TEXT NOT NULL,
                    policy_version TEXT NOT NULL, engine_mode TEXT NOT NULL,
                    payload TEXT NOT NULL, updated REAL NOT NULL,
                    PRIMARY KEY(image_url, model_version, policy_version, engine_mode)
                );
            """)
            self.connection.commit()

    @property
    def db(self) -> sqlite3.Connection:
        if self.connection is None:
            raise RuntimeError("Batch store is not open")
        return self.connection

    def recover_interrupted(self) -> list[str]:
        with self.lock, self.db:
            self.db.execute("UPDATE batches SET status='queued', error=NULL, updated=? WHERE status='running'", (time.time(),))
            self.db.execute("UPDATE batches SET status='cancelled', updated=? WHERE status='queued' AND cancel_requested=1", (time.time(),))
            return [r[0] for r in self.db.execute("SELECT batch_id FROM batches WHERE status='queued' ORDER BY created")]

    def create(self, batch_id: str, urls: list[str], save_annotations: bool, info: dict) -> tuple[dict, bool]:
        payload = {"images": [{"url": url} for url in urls], "save_annotations": save_annotations}
        identity = {**payload, **{k: info[k] for k in ["model_version", "policy_version", "engine_mode"]}}
        request_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        with self.lock, self.db:
            old = self.db.execute("SELECT request_hash FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if old:
                if old[0] != request_hash:
                    raise BatchConflict("batch_id already belongs to different input or model/policy versions")
                return self.get(batch_id), False
            now = time.time()
            self.db.execute("INSERT INTO batches VALUES (?, ?, ?, 'queued', NULL, 0, ?, ?, ?, ?, ?)",
                (batch_id, request_hash, json.dumps(payload), info["model_version"], info["policy_version"], info["engine_mode"], now, now))
            return self.get(batch_id), True

    def get(self, batch_id: str) -> dict:
        with self.lock:
            row = self.db.execute("SELECT * FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if row is None:
                raise BatchNotFound(batch_id)
            request = json.loads(row["payload"])
            by_url = {r["image_url"]: json.loads(r["payload"]) for r in self.db.execute("SELECT image_url,payload FROM results WHERE batch_id=?", (batch_id,))}
            results = [by_url[item["url"]] for item in request["images"] if item["url"] in by_url]
            answer = {"batch_id": batch_id, "status": row["status"], "completed": len(results),
                      "total": len(request["images"]), "results": results,
                      "model_version": row["model_version"], "policy_version": row["policy_version"], "engine_mode": row["engine_mode"]}
            if row["error"]:
                answer["error"] = row["error"]
            return answer

    def request(self, batch_id: str) -> dict:
        with self.lock:
            row = self.db.execute("SELECT payload FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if row is None:
                raise BatchNotFound(batch_id)
            return json.loads(row[0])

    def set_status(self, batch_id: str, status: str, error: str | None = None) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE batches SET status=?,error=?,updated=? WHERE batch_id=?", (status, error, time.time(), batch_id))

    def cancel(self, batch_id: str) -> dict:
        with self.lock, self.db:
            current = self.get(batch_id)
            if current["status"] not in TERMINAL:
                status = "cancelled" if current["status"] == "queued" else current["status"]
                self.db.execute("UPDATE batches SET cancel_requested=1,status=?,updated=? WHERE batch_id=?", (status, time.time(), batch_id))
            return self.get(batch_id)

    def is_cancelled(self, batch_id: str) -> bool:
        with self.lock:
            row = self.db.execute("SELECT cancel_requested FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            return bool(row and row[0])

    def save_result(self, batch_id: str, result: dict) -> None:
        with self.lock, self.db:
            row = self.db.execute("SELECT model_version,policy_version,engine_mode FROM batches WHERE batch_id=?", (batch_id,)).fetchone()
            if row is None:
                raise BatchNotFound(batch_id)
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
            self.db.execute("INSERT OR IGNORE INTO results VALUES (?,?,?)", (batch_id, result["image_url"], payload))
            self.db.execute("INSERT OR REPLACE INTO decision_cache VALUES (?,?,?,?,?,?)",
                (result["image_url"], row[0], row[1], row[2], payload, time.time()))
            self.db.execute("UPDATE batches SET updated=? WHERE batch_id=?", (time.time(), batch_id))

    def cached(self, url: str, info: dict) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT payload FROM decision_cache WHERE image_url=? AND model_version=? AND policy_version=? AND engine_mode=?",
                (url, info["model_version"], info["policy_version"], info["engine_mode"])).fetchone()
            return json.loads(row[0]) if row else None

    def close(self) -> None:
        with self.lock:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            if self.owner_file is not None:
                self.owner_file.close()
                self.owner_file = None

