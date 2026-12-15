
import sqlite3
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "pawsense.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS behavior_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_date TEXT NOT NULL,
                category TEXT NOT NULL,
                behavior TEXT NOT NULL,
                details TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def add_record(record_date, category, behavior, details):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO behavior_records
            (record_date, category, behavior, details, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            record_date,
            category,
            behavior,
            details,
            datetime.now().isoformat(timespec="seconds")
        ))
        conn.commit()


def get_records():
    with get_connection() as conn:
        records = conn.execute("""
            SELECT *
            FROM behavior_records
            ORDER BY record_date DESC, id DESC
        """).fetchall()

        return [dict(record) for record in records]


def update_record(record_id, record_date, category, behavior, details):
    """修改既有觀察紀錄"""

    with get_connection() as conn:
        conn.execute("""
            UPDATE behavior_records
            SET record_date = ?,
                category = ?,
                behavior = ?,
                details = ?
            WHERE id = ?
        """, (
            record_date,
            category,
            behavior,
            details,
            record_id
        ))
        conn.commit()


def delete_record(record_id):
    with get_connection() as conn:
        conn.execute("""
            DELETE FROM behavior_records
            WHERE id = ?
        """, (record_id,))
        conn.commit()
