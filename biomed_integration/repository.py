from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

class DatabaseUnavailable(Exception):
    pass

class LiteratureRepository:
    def __init__(self, path: Path):
        self.path = Path(path)

    @contextmanager
    def connection(self):
        if not self.path.is_file():
            raise DatabaseUnavailable("Literature database is missing.")
        try:
            with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                columns = {row[1] for row in conn.execute("PRAGMA table_info(papers)")}
                if not {"pmid", "title"}.issubset(columns):
                    raise DatabaseUnavailable("Literature database schema is incompatible.")
                yield conn, columns
        except (sqlite3.Error, OSError) as exc:
            raise DatabaseUnavailable("Literature database is unavailable.") from exc

    def count(self):
        with self.connection() as (conn, _):
            return conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def search(self, query: str, limit: int):
        with self.connection() as (conn, cols):
            fields = [f"CAST({name} AS TEXT) AS {name}" if name in cols else f"NULL AS {name}" for name in ("pmid", "title", "journal", "year")]
            text_fields = [name for name in ("title", "abstract", "journal") if name in cols]
            predicate = " OR ".join(f"instr(lower(coalesce({name}, '')), lower(?)) > 0" for name in text_fields)
            sql = f"SELECT {', '.join(fields)} FROM papers WHERE ({predicate}) ORDER BY pmid LIMIT ?"
            rows = conn.execute(sql, [query] * len(text_fields) + [limit]).fetchall()
            return [dict(row) for row in rows]
