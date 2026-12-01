"""Durable UI jobs and annotations; the existing catalog owns papers and chats.

SQLite connection and job projection. See THIRD_PARTY_NOTICES.md for source
acknowledgements. No credentials are stored here.
"""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


class WorkspaceStore:
    def __init__(self, root):
        self.path = Path(root) / "workspace.sqlite3"
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, session_id TEXT,
                    status TEXT NOT NULL DEFAULT 'queued', input TEXT NOT NULL,
                    result TEXT, error TEXT,
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                );
                CREATE TABLE IF NOT EXISTS document_metadata (
                    document_id TEXT PRIMARY KEY, title TEXT NOT NULL, tags TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workspace_preferences (
                    name TEXT PRIMARY KEY, value TEXT NOT NULL
                );
            """)

    def preference(self, name):
        with self.connect() as db:
            row=db.execute('SELECT value FROM workspace_preferences WHERE name=?',(name,)).fetchone()
        return json.loads(row['value']) if row else None

    def set_preference(self, name, value):
        with self.connect() as db:
            db.execute('INSERT INTO workspace_preferences(name,value) VALUES (?,?) ON CONFLICT(name) DO UPDATE SET value=excluded.value',
                       (name,dumps(value)))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, kind, payload, session_id=None):
        jid = uuid4().hex
        with self.connect() as db:
            if db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0] >= 16:
                raise ValueError("等待任务较多，请稍后再提交")
            if session_id and db.execute("SELECT 1 FROM jobs WHERE session_id=? AND status IN ('queued','running')", (session_id,)).fetchone():
                raise ValueError("当前会话已有任务，请等待完成或停止生成")
            db.execute("INSERT INTO jobs(id,kind,session_id,input) VALUES (?,?,?,?)", (jid, kind, session_id, dumps(payload)))
        return jid

    def get(self, jid):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        if row is None:
            raise KeyError(jid)
        payload = json.loads(row['input'])
        return {"id": row['id'], "kind": row['kind'], "session_id": row['session_id'],
                "status": row['status'], "question": payload.get('question', ''),
                "created_at": row['created_at'], "result": json.loads(row['result']) if row['result'] else None,
                "error": row['error'], "input": payload}

    def jobs(self, session_id=None):
        with self.connect() as db:
            rows = db.execute("SELECT id FROM jobs WHERE session_id=? ORDER BY rowid", (session_id,)) if session_id else db.execute(
                "SELECT id FROM jobs WHERE kind!='chat' ORDER BY rowid DESC LIMIT 30")
            ids = [row[0] for row in rows]
        return [self.get(jid) for jid in ids]

    def update(self, jid, status, *, result=None, error=None):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?,result=?,error=? WHERE id=?", (status, dumps(result) if result is not None else None, error, jid))

    def recover(self):
        with self.connect() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM jobs WHERE status IN ('queued','running')")]
            db.execute("UPDATE jobs SET status='error',error=? WHERE status IN ('queued','running')", ('服务已重启，本次任务未完成；请重新提交。',))
        return [self.get(jid) for jid in ids]

    def metadata(self):
        with self.connect() as db:
            return {row['document_id']: {'title': row['title'], 'tags': json.loads(row['tags'])}
                    for row in db.execute("SELECT * FROM document_metadata")}

    def set_metadata(self, document_id, title, tags):
        if not isinstance(title, str) or not title.strip() or len(title) > 200:
            raise ValueError('文献标题应为 1–200 字符')
        if not isinstance(tags, list) or len(tags) > 12 or any(not isinstance(t, str) or not t.strip() or len(t) > 32 for t in tags):
            raise ValueError('标签最多 12 个，每个 1–32 字符')
        with self.connect() as db:
            db.execute("INSERT INTO document_metadata VALUES (?,?,?) ON CONFLICT(document_id) DO UPDATE SET title=excluded.title,tags=excluded.tags",
                       (document_id, title.strip(), dumps(list(dict.fromkeys(t.strip() for t in tags)))))
