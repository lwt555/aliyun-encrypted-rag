import sqlite3, sys, io
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
DB_PATH = Path(__file__).parent / "chain_data" / "vprag_chain.db"

conn = sqlite3.connect(str(DB_PATH))
conn.row_factory = sqlite3.Row

for table in [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()]:
    rows = conn.execute(f"SELECT * FROM '{table}'").fetchall()
    print(f"===== {table} ({len(rows)}) ======")
    for row in rows:
        d = dict(row)
        line = "  "
        for k in d:
            v = str(d[k]) if d[k] is not None else "NULL"
            line += f"{k}={v[:80]}  "
        print(line.strip())
    print()

conn.close()
