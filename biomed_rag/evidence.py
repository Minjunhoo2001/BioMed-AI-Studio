
import sqlite3
from contextlib import closing
from pathlib import Path

class EvidenceRepository:
    # Read-only access to the existing papers table.
    def __init__(self, database_path):
        self.database_path = Path(database_path)

    def fetch_by_pmids(self, pmids):
        unique = list(dict.fromkeys(str(x) for x in pmids))
        if not unique:
            return {}
        if not self.database_path.is_file():
            raise FileNotFoundError("Literature database is missing.")

        placeholders = ",".join("?" for _ in unique)
        uri = self.database_path.resolve().as_uri() + "?mode=ro"
        sql = (
            "SELECT pmid, title, abstract, journal, year, url "
            f"FROM papers WHERE pmid IN ({placeholders})"
        )
        try:
            with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                rows = conn.execute(sql, unique).fetchall()
        except sqlite3.Error as exc:
            raise RuntimeError("Unable to read evidence from the literature database.") from exc

        return {
            str(row["pmid"]): {
                "pmid": str(row["pmid"]),
                "title": row["title"] or "",
                "abstract": row["abstract"] or "",
                "journal": row["journal"],
                "year": row["year"],
                "url": row["url"],
            }
            for row in rows
        }

from .quote_policy import normalize_quote

def build_context(evidence_items, max_total_chars=18000, max_abstract_chars=4500):
    # Keep the exact abstract substring sent to the model for later quote checking.
    blocks = []
    used = 0
    for item in evidence_items:
        abstract = (item["abstract"] or "").strip()
        shortened = abstract[:max_abstract_chars]
        if not shortened:
            continue
        block = (
            f"[PMID: {item['pmid']}]\n"
            f"Title: {item['title']}\n"
            f"Journal: {item.get('journal') or 'Unknown'}\n"
            f"Year: {item.get('year') or 'Unknown'}\n"
            f"Abstract:\n{shortened}"
        )
        if used + len(block) > max_total_chars:
            break
        item["abstract_for_prompt"] = shortened
        item["abstract_truncated"] = len(abstract) > len(shortened)
        blocks.append(block)
        used += len(block)
    return "\n\n---\n\n".join(blocks)
