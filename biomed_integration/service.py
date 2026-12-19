from .repository import LiteratureRepository

class LiteratureService:
    def __init__(self, repo: LiteratureRepository):
        self.repo = repo

    def search(self, query: str, limit: int):
        query = query.strip()
        if len(query) < 2:
            raise ValueError("Query must contain at least two non-whitespace characters.")
        items = self.repo.search(query, limit)
        return {"query": query, "method": "sqlite_literal_substring", "source": "local_literature_db", "returned": len(items), "items": items}
