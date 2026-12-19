
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


class SemanticSearch:

    def __init__(self, index_path, device="cpu"):

        with np.load(
            index_path,
            allow_pickle=False
        ) as index:

            self.embeddings = index["embeddings"]
            self.pmids = index["pmids"]
            self.model_name = index["model"].item()
            self.corpus_hash = index["corpus_hash"].item()

        self.model = SentenceTransformer(
            self.model_name,
            device=device
        )

        if len(self.pmids) != len(self.embeddings):
            raise ValueError("Index alignment error")

        if (
            self.embeddings.shape[1]
            != self.model.get_sentence_embedding_dimension()
        ):
            raise ValueError("Embedding dimension mismatch")

    def search(self, query, top_k=10):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        query_embedding = self.model.encode(
            ["query: " + query.strip()],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

        scores = self.embeddings @ query_embedding

        indices = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        return pd.DataFrame({
            "rank": np.arange(1, len(indices) + 1),
            "pmid": self.pmids[indices],
            "similarity": scores[indices]
        })
