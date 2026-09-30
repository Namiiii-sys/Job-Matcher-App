from rank_bm25 import BM25Okapi
from langsmith import traceable

class keywordSearch:
    @traceable(name="BM25 Retrieval")
    def search(self, jobs, query: str, top_k: int = 20):
        if not jobs:
            return []

        tokenized_corpus = [
            f"{job['title']} {job['tags']} {job['description']}"
            .lower()
            .split()
            for job in jobs
        ]

        bm25 = BM25Okapi(tokenized_corpus)

        tokenized_query = query.lower().split()

        scores = bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(jobs, scores),
            key=lambda x: x[1],
            reverse=True
        )

        ranked = [
            (job["id"], float(score))
            for job, score in ranked
            if score > 0
        ][:top_k]

        return ranked