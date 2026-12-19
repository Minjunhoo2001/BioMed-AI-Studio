
import sqlite3
import pandas as pd

from pathlib import Path
from contextlib import closing
from pydantic import BaseModel, Field, ConfigDict

from src.bm25_search import BM25Search


# ===============================
# 1. Tool argument schemas
# ===============================

class ToolArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )


class CountArguments(ToolArguments):
    pass


class SearchArguments(ToolArguments):

    query: str = Field(
        min_length=1,
        max_length=300
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=5
    )


class PaperArguments(ToolArguments):

    pmid: str = Field(
        pattern=r"^\d{1,12}$"
    )


# ===============================
# 2. Tool registry
# ===============================

class BiomedicalTools:

    def __init__(self, db_path):

        self.db_path = Path(db_path).resolve()

        if not self.db_path.is_file():
            raise FileNotFoundError(self.db_path)

        # Reuse the existing BM25 engine

        with closing(self._connect()) as conn:

            papers = pd.read_sql_query("""
                SELECT pmid, title, abstract
                FROM papers
                WHERE title IS NOT NULL
                  AND TRIM(title) != ''
                ORDER BY pmid
            """, conn)

        papers["pmid"] = papers["pmid"].astype(str)

        papers["abstract"] = (
            papers["abstract"].fillna("")
        )

        self.bm25 = BM25Search(papers)

        self.registry = {

            "count_papers": (
                CountArguments,
                self.count_papers,
                "Count all papers in the local literature database."
            ),

            "search_literature": (
                SearchArguments,
                self.search_literature,
                "Search local biomedical literature using English "
                "keywords. Returns PMIDs and paper titles."
            ),

            "get_paper_details": (
                PaperArguments,
                self.get_paper_details,
                "Retrieve paper metadata and abstract using "
                "an existing PMID."
            )
        }

    def _connect(self):

        # Read-only database connection

        conn = sqlite3.connect(
            self.db_path.as_uri() + "?mode=ro",
            uri=True,
            timeout=15
        )

        conn.row_factory = sqlite3.Row

        return conn

    # ===============================
    # 3. Actual tool implementations
    # ===============================

    def count_papers(self):

        with closing(self._connect()) as conn:

            count = conn.execute(
                "SELECT COUNT(*) FROM papers"
            ).fetchone()[0]

        return {
            "paper_count": count
        }

    def search_literature(self, query, top_k=3):

        hits = self.bm25.search(
            query,
            top_k=top_k
        )

        records = []

        for _, row in hits.iterrows():

            records.append({
                "pmid": str(row["pmid"]),
                "title": str(row["title"])[:240],
                "bm25_score": round(
                    float(row["bm25_score"]), 4
                )
            })

        return {
            "query": query,
            "returned_hits": len(records),
            "papers": records
        }

    def get_paper_details(self, pmid):

        with closing(self._connect()) as conn:

            row = conn.execute("""
                SELECT pmid, title, abstract,
                       journal, year, doi, url
                FROM papers
                WHERE pmid = ?
            """, (pmid,)).fetchone()

        if row is None:

            return {
                "found": False,
                "pmid": pmid
            }

        result = dict(row)

        abstract = result.get("abstract") or ""

        result["abstract"] = abstract[:1800]

        result["abstract_truncated"] = (
            len(abstract) > 1800
        )

        result["found"] = True

        return result

    # ===============================
    # 4. Generate tool schemas
    # ===============================

    def schemas(self):

        tools = []

        for name, item in self.registry.items():

            schema, function, description = item

            tools.append({

                "type": "function",

                "function": {
                    "name": name,
                    "description": description,
                    "parameters": (
                        schema.model_json_schema()
                    )
                }
            })

        return tools

    # ===============================
    # 5. Validate and execute
    # ===============================

    def execute(self, name, arguments):

        if name not in self.registry:

            raise ValueError(
                f"Unknown tool: {name}"
            )

        schema, function, _ = self.registry[name]

        validated = schema.model_validate(
            arguments
        )

        return function(
            **validated.model_dump()
        )
