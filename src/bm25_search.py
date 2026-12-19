
import re
import numpy as np
import pandas as pd

from collections import Counter, defaultdict


STOPWORDS = {
    "a", "an", "the", "is", "are", "was",
    "were", "of", "in", "on", "at", "to",
    "for", "and", "or", "with", "by",
    "from", "as", "be", "this", "that"
}


def tokenize(text):

    text = str(text).lower()

    # Normalize different dash characters
    text = re.sub(r"[‐‑–—−]", "-", text)

    tokens = re.findall(
        r"[a-z0-9]+(?:[-_.][a-z0-9]+)*",
        text
    )

    return [
        token for token in tokens
        if token not in STOPWORDS
    ]


class BM25Search:

    def __init__(
        self,
        papers_df,
        k1=1.5,
        b=0.75
    ):

        self.papers = (
            papers_df.copy().reset_index(drop=True)
        )

        self.k1 = k1
        self.b = b
        self.N = len(self.papers)

        if self.N == 0:
            raise ValueError("Empty corpus")

        self.postings = defaultdict(list)
        self.document_lengths = []

        for i, paper in self.papers.iterrows():

            text = (
                str(paper["title"])
                + " "
                + str(paper["abstract"])
            )

            tokens = tokenize(text)

            counts = Counter(tokens)

            self.document_lengths.append(
                len(tokens)
            )

            for term, frequency in counts.items():

                self.postings[term].append(
                    (i, frequency)
                )

        self.document_lengths = np.array(
            self.document_lengths,
            dtype=float
        )

        self.avgdl = (
            self.document_lengths.mean()
        )

        if self.avgdl <= 0:
            raise ValueError("No searchable tokens")

        self.idf = {
            term: np.log1p(
                (self.N - len(postings) + 0.5)
                / (len(postings) + 0.5)
            )
            for term, postings
            in self.postings.items()
        }

    def search(self, query, top_k=10):

        if top_k < 1:
            raise ValueError("top_k must be positive")

        query_tokens = set(tokenize(query))

        scores = np.zeros(
            self.N,
            dtype=float
        )

        for term in query_tokens:

            if term not in self.postings:
                continue

            for idx, tf in self.postings[term]:

                dl = self.document_lengths[idx]

                numerator = tf * (self.k1 + 1)

                denominator = (
                    tf
                    + self.k1 * (
                        1 - self.b
                        + self.b * dl / self.avgdl
                    )
                )

                scores[idx] += (
                    self.idf[term]
                    * numerator / denominator
                )

        indices = np.argsort(
            -scores,
            kind="stable"
        )

        indices = indices[
            scores[indices] > 0
        ][:top_k]

        results = self.papers.iloc[
            indices
        ].copy()

        results.insert(
            0, "rank",
            np.arange(1, len(results) + 1)
        )

        results.insert(
            1, "bm25_score",
            scores[indices]
        )

        return results
