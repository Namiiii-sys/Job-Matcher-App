from .semantic import SemanticRetriever
from .keyword import keywordSearch
from .Fusion import RRF


#             User Query

#                  │

#       ┌──────────┴──────────┐

#       ▼                     ▼

#  Semantic Search       BM25 Search

#       │                     │

#       ▼                     ▼

#  Top 20 IDs            Top 20 IDs

#       └──────────┬──────────┘

#                  ▼

#             RRF Fusion


class HybridRetriever:

    def __init__(self):
        self.semantic = SemanticRetriever()
        self.keyword = keywordSearch(self.semantic.collection)

    def search(self, query):
        semantic_results = self.semantic.search(query, top_k=20)
        semantic_ids = semantic_results["ids"][0]

        bm25_results, all_docs = self.keyword.search(query, top_k=20)

        keyword_ids = [
            doc[0]
            for doc in bm25_results
            if doc[1] > 0
        ]

        fused = RRF(
            semantic_ids,
            keyword_ids
        )
        
        print("\n================ RRF RESULTS ================")


        lookup = {
            all_docs["ids"][i]: {
                "document": all_docs["documents"][i],
                "metadata": all_docs["metadatas"][i]
            }
            for i in range(len(all_docs["ids"]))
        }
        
        for rank, (doc_id, score) in enumerate(fused, start=1):
            job = lookup[doc_id]["metadata"]
            print(
                f"{rank:2d}. "
                f"{job['title'][:40]:40} | "
                f"{job['company'][:20]:20} | "
                f"{score:.4f}"
            )
            print("=============================================\n")

        final = []
        seen_jobs = set()


        for doc_id, score in fused:
            job = lookup[doc_id]
            metadata = job["metadata"]
            job_id = metadata["job_id"]

            if job_id in seen_jobs:
                continue

            seen_jobs.add(job_id)

            final.append({
                "score": score,
                "job_id": job_id,
                "title": job['metadata']['title'],
                "company": job["metadata"]["company"],
                "salary": job["metadata"]["salary_min"],
                "text": job["document"]
            })

        return final