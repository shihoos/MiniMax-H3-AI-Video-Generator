from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class ProductionJobQueue:
    """Small persistent SQLite queue; designed to keep UI lifetime separate from job state."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path).resolve()
        self.last_reconciliation_errors: list[str] = []
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._session() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, production_id TEXT NOT NULL, plan_path TEXT NOT NULL,
                status TEXT NOT NULL, payload_json TEXT NOT NULL, result_json TEXT, error TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL,
                worker_token TEXT, lease_expires_at REAL, heartbeat_at REAL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS job_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL, event TEXT NOT NULL, status TEXT NOT NULL,
                created_at REAL NOT NULL, worker_token TEXT, details_json TEXT
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_job_events_job_id ON job_events(job_id)")
            columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            for name, ddl in ((
                "worker_token", "ALTER TABLE jobs ADD COLUMN worker_token TEXT"),
                ("lease_expires_at", "ALTER TABLE jobs ADD COLUMN lease_expires_at REAL"),
                ("heartbeat_at", "ALTER TABLE jobs ADD COLUMN heartbeat_at REAL"),
            ):
                if name not in columns:
                    conn.execute(ddl)

    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @contextmanager
    def _session(self):
        """Open a short-lived connection and always close it."""
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    @staticmethod
    def _record_event(conn, job_id: str, event: str, status: str, *, worker_token: str | None = None, details: dict[str, Any] | None = None) -> None:
        conn.execute(
            "INSERT INTO job_events (job_id, event, status, created_at, worker_token, details_json) VALUES (?, ?, ?, ?, ?, ?)",
            (str(job_id), str(event), str(status), time.time(), worker_token, json.dumps(details or {}, ensure_ascii=False)),
        )

    def submit(self, production_id: str, plan_path: Path, payload: dict[str, Any] | None = None) -> str:
        job_id = str(uuid.uuid4())
        now = time.time()
        with self._lock, self._session() as conn:
            conn.execute("INSERT INTO jobs (job_id, production_id, plan_path, status, payload_json, result_json, error, created_at, updated_at, worker_token, lease_expires_at, heartbeat_at) VALUES (?, ?, ?, 'queued', ?, NULL, NULL, ?, ?, NULL, NULL, NULL)", (job_id, str(production_id), str(Path(plan_path).resolve()), json.dumps(payload or {}, ensure_ascii=False), now, now))
            self._record_event(conn, job_id, "submitted", "queued", details={"production_id": str(production_id)})
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def claim_next(self, lease_seconds: float = 21600.0) -> dict[str, Any] | None:
        worker_token = str(uuid.uuid4())
        now = time.time()
        with self._lock, self._session() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1"
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                cur = conn.execute(
                    "UPDATE jobs SET status='running', updated_at=?, heartbeat_at=?, lease_expires_at=?, worker_token=? WHERE job_id=? AND status='queued'",
                    (now, now, now + float(lease_seconds), worker_token, row['job_id']),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK")
                    return None
                claimed = conn.execute("SELECT * FROM jobs WHERE job_id=?", (row['job_id'],)).fetchone()
                self._record_event(conn, row['job_id'], "claimed", "running", worker_token=worker_token)
                conn.execute("COMMIT")
                return dict(claimed) if claimed else None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def heartbeat(self, job_id: str, worker_token: str, lease_seconds: float = 21600.0) -> bool:
        now = time.time()
        with self._session() as conn:
            cur = conn.execute(
                "UPDATE jobs SET updated_at=?, heartbeat_at=?, lease_expires_at=? WHERE job_id=? AND status='running' AND worker_token=?",
                (now, now, now + float(lease_seconds), job_id, worker_token),
            )
            return cur.rowcount == 1

    def complete(self, job_id: str, result: dict[str, Any], worker_token: str | None = None) -> None:
        with self._session() as conn:
            if worker_token:
                cur = conn.execute(
                    "UPDATE jobs SET status='completed', result_json=?, updated_at=?, lease_expires_at=NULL, error=NULL WHERE job_id=? AND status='running' AND worker_token=?",
                    (json.dumps(result, ensure_ascii=False), time.time(), job_id, worker_token),
                )
            else:
                # Legacy tokenless rows only; never let a tokenless caller
                # overwrite a job owned by a leased worker.
                cur = conn.execute(
                    "UPDATE jobs SET status='completed', result_json=?, updated_at=?, lease_expires_at=NULL, error=NULL WHERE job_id=? AND status='running' AND worker_token IS NULL",
                    (json.dumps(result, ensure_ascii=False), time.time(), job_id),
                )
            if cur.rowcount != 1:
                raise RuntimeError(f"Could not complete job {job_id}; lease ownership was lost.")
            self._record_event(conn, job_id, "completed", "completed", worker_token=worker_token)

    def fail(self, job_id: str, error: str, worker_token: str | None = None) -> None:
        with self._session() as conn:
            if worker_token:
                cur = conn.execute(
                    "UPDATE jobs SET status='failed', error=?, updated_at=?, lease_expires_at=NULL WHERE job_id=? AND status='running' AND worker_token=?",
                    (str(error), time.time(), job_id, worker_token),
                )
            else:
                cur = conn.execute(
                    "UPDATE jobs SET status='failed', error=?, updated_at=?, lease_expires_at=NULL WHERE job_id=? AND status='running' AND worker_token IS NULL",
                    (str(error), time.time(), job_id),
                )
            if cur.rowcount != 1:
                raise RuntimeError(f"Could not fail job {job_id}; lease ownership was lost.")
            self._record_event(conn, job_id, "failed", "failed", worker_token=worker_token, details={"error": str(error)[:500]})

    def recover_stale(self, max_age_seconds: float = 21600.0) -> int:
        now = time.time()
        cutoff = now - float(max_age_seconds)
        with self._session() as conn:
            cur = conn.execute(
                "UPDATE jobs SET status='queued', updated_at=?, worker_token=NULL, lease_expires_at=NULL, heartbeat_at=NULL, error=NULL, result_json=NULL "
                "WHERE status='running' AND ((lease_expires_at IS NULL AND updated_at < ?) OR (lease_expires_at IS NOT NULL AND lease_expires_at < ?))",
                (now, cutoff, now),
            )
            if int(cur.rowcount):
                conn.execute(
                    "INSERT INTO job_events (job_id, event, status, created_at, worker_token, details_json) "
                    "SELECT job_id, 'recovered_stale', 'queued', ?, NULL, '{}' FROM jobs WHERE status='queued' AND updated_at=?",
                    (now, now),
                )
            return int(cur.rowcount)
    def end_jobs(self, statuses: tuple[str, ...], error: str, job_id: str | None = None) -> int:
        """Mark unfinished jobs as failed: a Stop click, or a job left behind by a closed app."""
        marks = ",".join("?" for _ in statuses)
        clause, values = ("" , []) if job_id is None else (" AND job_id=?", [str(job_id)])
        with self._session() as conn:
            cur = conn.execute(
                f"UPDATE jobs SET status='failed', error=?, updated_at=?, lease_expires_at=NULL WHERE status IN ({marks}){clause}",
                (str(error), time.time(), *statuses, *values),
            )
            return int(cur.rowcount)

    def reconcile_plan_states(self, plan_store) -> int:
        """Materialize authoritative SQLite job state into plan JSON atomically.

        Queue rows are authoritative. Reconciliation uses ProductionPlanStore's
        single job-state transition path so stale final_video/job_result values are
        cleared when a completed job is requeued, retried, or failed.
        """
        changed = 0
        errors: list[str] = []
        with self._session() as conn:
            rows = [dict(row) for row in conn.execute("SELECT * FROM jobs ORDER BY created_at").fetchall()]
        # A plan that was retried has older jobs too; only its newest job describes it.
        newest = {str(Path(row["plan_path"]).resolve()): row for row in rows}
        for row in newest.values():
            plan_path = Path(row["plan_path"]).resolve()
            if not plan_path.is_file():
                continue
            try:
                with plan_store.lock(plan_path):
                    before = plan_store.load_unlocked(plan_path)
                    result = {}
                    if row.get("result_json"):
                        try:
                            parsed = json.loads(row["result_json"])
                        except (TypeError, ValueError) as exc:
                            errors.append(f"{plan_path}: invalid result_json for job {row.get('job_id')}: {exc}")
                            parsed = None
                        if isinstance(parsed, dict):
                            result = parsed
                    after = plan_store.set_job_state_unlocked(
                        plan_path,
                        job_id=str(row.get("job_id", "")),
                        status=str(row.get("status", "unknown")),
                        error=str(row.get("error", "") or ""),
                        result=result,
                    )
                    if before != after:
                        changed += 1
            except Exception as exc:
                errors.append(f"{plan_path}: {exc}")
        self.last_reconciliation_errors = errors
        if errors:
            print("[JOB QUEUE] reconciliation warnings:", *errors, sep="\n", flush=True)
        return changed

