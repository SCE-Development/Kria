import sqlite3
from pathlib import Path

DB_PATH = Path("app.db")
SCHEMA_PATH = Path("schema.sql")


def init_db(db_path: Path = DB_PATH, schema_path: Path = SCHEMA_PATH) -> None:
    sql_script = schema_path.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        # Enable foreign key enforcement (disabled by default in SQLite)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(sql_script)


if __name__ == "__main__":
    init_db()
