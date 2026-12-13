"""Print the actual tables and columns in the supplied SQLite dataset."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from config import DATASET_DIR


def inspect_database(path: Path) -> list[tuple[str, list[tuple]]]:
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        result = []
        for (table,) in tables:
            columns = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            result.append((table, columns))
    return result


def main() -> None:
    databases = sorted(DATASET_DIR.glob("*.sqlite"))
    print(f"Dataset: {DATASET_DIR}")
    print(f"SQLite databases found: {len(databases)}")
    for path in databases:
        print(f"\n## {path.name}")
        for table, columns in inspect_database(path):
            print(f"### {table}")
            for cid, name, kind, notnull, default, pk in columns:
                print(f"  {name}: {kind or 'ANY'}{' PRIMARY KEY' if pk else ''}{' NOT NULL' if notnull else ''}")
    briefs = sorted((DATASET_DIR / "campaign_briefs").glob("*"))
    print(f"\n## Campaign briefs ({len(briefs)})")
    for path in briefs:
        if path.is_file():
            print(f"### {path.name} ({path.stat().st_size} bytes)")
            print(path.read_text(encoding="utf-8")[:5000])


if __name__ == "__main__":
    main()
