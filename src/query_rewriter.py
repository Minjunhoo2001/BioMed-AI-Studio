
import re
import requests

from pydantic import BaseModel, Field
from functools import lru_cache


class SearchQuery(BaseModel):

    search_query: str = Field(
        min_length=1,
        max_length=300
    )


SYSTEM_PROMPT = """
You convert biomedical research questions
into concise English search queries.

Rules:
1. Output English biomedical search terms.
2. Preserve the original research intent.
3. Preserve species names, diseases, genes,
   methods and numerical constraints.
4. Include useful synonyms only when appropriate.
5. Do not introduce unrelated diseases,
   organisms or research assumptions.
6. Do not answer the research question.
7. Return only the structured JSON response.
"""


class QueryRewriter:

    def __init__(
        self,
        model="qwen3:4b",
        base_url="http://localhost:11434"
    ):

        self.model = model
        self.base_url = base_url

    @lru_cache(maxsize=256)
    def rewrite(self, query):

        query = query.strip()

        if not query:
            raise ValueError("Empty query")

        # English queries do not require translation
        if not re.search(r"[\u4e00-\u9fff]", query):

            return query

        response = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                "format": SearchQuery.model_json_schema(),
                "stream": False,
                "think": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": 2048,
                    "num_predict": 256
                }
            },
            timeout=120
        )

        response.raise_for_status()

        raw = response.json()

        if raw.get("done_reason") == "length":
            raise ValueError("Rewritten query was truncated")

        result = SearchQuery.model_validate_json(
            raw["message"]["content"]
        )

        rewritten = result.search_query.strip()

        if not rewritten or re.search(
            r"[\u4e00-\u9fff]", rewritten
        ):
            raise ValueError("Invalid English search query")

        return rewritten
