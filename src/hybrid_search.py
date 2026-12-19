
import pandas as pd

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings,
    k=60,
    weights=None
):

    if k < 0:
        raise ValueError("k must be non-negative")

    scores = defaultdict(float)

    rank_details = defaultdict(dict)

    if weights is None:

        weights = {
            name: 1.0
            for name in rankings
        }

    for name, ranking in rankings.items():

        weight = float(weights.get(name, 1.0))

        if weight < 0:
            raise ValueError("Weights must be non-negative")

        if weight == 0:
            continue

        pmids = list(dict.fromkeys(
            ranking["pmid"].astype(str)
        ))

        for rank, pmid in enumerate(
            pmids, start=1
        ):

            contribution = weight / (k + rank)

            scores[pmid] += contribution

            rank_details[pmid][name] = rank

    records = []

    for pmid, score in scores.items():

        records.append({

            "pmid": pmid,

            "rrf_score": score,

            "bm25_rank": rank_details[pmid].get(
                "bm25"
            ),

            "dense_rank": rank_details[pmid].get(
                "dense"
            ),

            "retriever_count": len(
                rank_details[pmid]
            )
        })

    columns = [
        "pmid",
        "rrf_score",
        "bm25_rank",
        "dense_rank",
        "retriever_count"
    ]

    results = pd.DataFrame(
        records,
        columns=columns
    )

    results = results.sort_values(
        ["rrf_score", "pmid"],
        ascending=[False, True]
    ).reset_index(drop=True)

    results.insert(
        0, "rank",
        range(1, len(results) + 1)
    )

    return results


class HybridSearch:

    def __init__(
        self,
        bm25_engine,
        semantic_engine,
        rewriter,
        papers_df
    ):

        self.bm25 = bm25_engine
        self.semantic = semantic_engine
        self.rewriter = rewriter

        self.papers = papers_df.copy()

        self.papers["pmid"] = (
            self.papers["pmid"].astype(str)
        )

        self.eligible_pmids = set(
            self.papers["pmid"]
        )

    def search(
        self,
        query,
        top_k=10,
        candidate_k=50,
        rrf_k=60,
        bm25_weight=1.0,
        dense_weight=1.0
    ):

        if not query.strip():
            raise ValueError("Empty query")

        if not 1 <= top_k <= candidate_k:
            raise ValueError("Invalid candidate size")

        rewrite_error = None

        try:

            sparse_query = (
                self.rewriter.rewrite(query)
                if self.rewriter
                else query
            )

        except Exception as error:

            sparse_query = query

            rewrite_error = str(error)

        # Sparse retrieval
        bm25_hits = self.bm25.search(
            sparse_query,
            top_k=candidate_k
        )

        bm25_hits["pmid"] = (
            bm25_hits["pmid"].astype(str)
        )

        bm25_hits = bm25_hits[
            bm25_hits["pmid"].isin(
                self.eligible_pmids
            )
        ]

        # Dense retrieval
        dense_hits = self.semantic.search(
            query,
            top_k=len(self.semantic.pmids)
        )

        dense_hits["pmid"] = (
            dense_hits["pmid"].astype(str)
        )

        dense_hits = dense_hits[
            dense_hits["pmid"].isin(
                self.eligible_pmids
            )
        ].head(candidate_k)

        # Rank fusion
        fused = reciprocal_rank_fusion(
            {
                "bm25": bm25_hits,
                "dense": dense_hits
            },
            k=rrf_k,
            weights={
                "bm25": bm25_weight,
                "dense": dense_weight
            }
        )

        final = fused.head(top_k).merge(
            self.papers,
            on="pmid",
            how="left",
            validate="one_to_one"
        )

        return {
            "original_query": query,
            "rewritten_query": sparse_query,
            "rewrite_error": rewrite_error,
            "bm25_hits": bm25_hits,
            "dense_hits": dense_hits,
            "fused_candidates": fused,
            "results": final
        }
