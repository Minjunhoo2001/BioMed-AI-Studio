
import re
import numpy as np
import pandas as pd

from sentence_transformers import CrossEncoder


class LiteratureReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
        device="cpu",
        model=None
    ):

        self.model = (
            model if model is not None
            else CrossEncoder(
                model_name,
                device=device,
                max_length=512
            )
        )

    def rerank(
        self,
        query,
        candidates,
        top_k=10,
        batch_size=8
    ):

        if not query.strip():
            raise ValueError("Empty query")

        if top_k < 1:
            raise ValueError("Invalid top_k")

        df = candidates.copy()

        if df.empty:

            df["reranker_score"] = pd.Series(
                dtype=float
            )

            return df

        # Preserve first-stage ranking
        df = df.rename(
            columns={"rank": "hybrid_rank"}
        )

        df["abstract"] = (
            df["abstract"].fillna("")
        )

        documents = (
            df["title"]
            + "\n"
            + df["abstract"]
        ).tolist()

        pairs = [
            (query, document)
            for document in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(df):
            raise ValueError("Score alignment error")

        if not np.isfinite(scores).all():
            raise ValueError("Invalid reranker scores")

        df["reranker_score"] = scores

        df = df.sort_values(
            "reranker_score",
            ascending=False,
            kind="stable"
        ).head(top_k).reset_index(drop=True)

        df.insert(
            0,
            "rank",
            np.arange(1, len(df) + 1)
        )

        return df


class AdvancedLiteratureSearch:

    def __init__(
        self,
        hybrid_engine,
        reranker
    ):

        self.hybrid_engine = hybrid_engine
        self.reranker = reranker

    def search(
        self,
        query,
        top_k=10,
        candidate_k=50
    ):

        output = self.hybrid_engine.search(
            query,
            top_k=candidate_k,
            candidate_k=candidate_k
        )

        candidates = output["results"]

        english_query = output["rewritten_query"]

        # English reranker: skip if translation fails
        if (
            output["rewrite_error"]
            or re.search(
                r"[\u4e00-\u9fff]",
                english_query
            )
        ):

            output["rerank_error"] = (
                "English query unavailable"
            )

            output["reranked_results"] = (
                candidates.head(top_k)
            )

            return output

        try:

            output["reranked_results"] = (
                self.reranker.rerank(
                    english_query,
                    candidates,
                    top_k=top_k
                )
            )

            output["rerank_error"] = None

        except Exception as error:

            output["rerank_error"] = str(error)

            output["reranked_results"] = (
                candidates.head(top_k)
            )

        return output
