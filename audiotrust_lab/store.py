"""Durable request attempts; a stopped in-flight request is never silently retried."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from .common import canonical, utc_now


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                identity TEXT NOT NULL,
                status TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                result TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attempts (
                job_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                status TEXT NOT NULL,
                result TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                PRIMARY KEY(job_id, attempt)
            );
        """)

    def close(self):
        self.db.close()

    def get(self, job_id):
        row = self.db.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["identity"] = json.loads(result["identity"])
        result["result"] = json.loads(result["result"])
        return result

    def recover_interrupted(self):
        rows = self.db.execute("SELECT job_id,attempt FROM jobs WHERE status='running'").fetchall()
        for row in rows:
            self.finish(row["job_id"], "unknown", {
                "error": "上次进程在请求中结束；服务端可能已生成并计费，需 RETRY_UNKNOWN=1 才会重发。"
            })
        return len(rows)

    def start(self, job_id, kind, identity):
        old = self.get(job_id)
        if old and old["identity"] != identity:
            raise ValueError("缓存任务标识冲突。")
        if old and old["status"] in {"ok", "running"}:
            raise ValueError("不允许重新发起已完成或进行中的请求。")
        attempt = old["attempt"] + 1 if old else 1
        now = utc_now()
        with self.db:
            self.db.execute("""
                INSERT INTO jobs VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(job_id) DO UPDATE SET status=excluded.status,
                    attempt=excluded.attempt, result=excluded.result, updated_at=excluded.updated_at
            """, (job_id, kind, canonical(identity), "running", attempt, "{}", now))
            self.db.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?)",
                            (job_id, attempt, "running", "{}", now, None))
        return attempt

    def finish(self, job_id, status, result):
        if status not in {"ok", "error", "unknown", "invalid_score"}:
            raise ValueError("无效的请求状态。")
        old = self.get(job_id)
        if not old or old["status"] != "running":
            raise ValueError("只能完成进行中的请求。")
        now, serialized = utc_now(), canonical(result)
        with self.db:
            self.db.execute("UPDATE jobs SET status=?,result=?,updated_at=? WHERE job_id=?",
                            (status, serialized, now, job_id))
            self.db.execute("UPDATE attempts SET status=?,result=?,finished_at=? WHERE job_id=? AND attempt=?",
                            (status, serialized, now, job_id, old["attempt"]))

    def attempts_for(self, job_ids):
        for job_id in sorted(set(job_ids)):
            for row in self.db.execute("SELECT * FROM attempts WHERE job_id=? ORDER BY attempt", (job_id,)):
                item = dict(row)
                item["result"] = json.loads(item["result"])
                yield item
