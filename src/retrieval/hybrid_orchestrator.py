from .semantic import SemanticRetriever
from .keyword import keywordSearch
from .Fusion import RRF
from .reranking import CrossEncoderReranker
from ingestion.api_client import fetch_live_jobs
from langsmith import traceable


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
        self.keyword = keywordSearch()
        self.reranker = CrossEncoderReranker()


    @traceable(name="Live Job Retrieval")
    def search(self, query):
      
        retrieval_query = query.semantic_query

        if query.skills:
            retrieval_query += " " + " ".join(query.skills)

        jobs = fetch_live_jobs(retrieval_query)
        jobs = self.__apply_filters(jobs, query)

        semantic_results = self.semantic.search(
            jobs = jobs,
            semantic_query = retrieval_query, 
            top_k=20)
        
        semantic_ids = semantic_results
        # print("\n========== SEMANTIC RANKING ==========")

        # for rank, doc_id in enumerate(semantic_ids, start=1):
        #     index = semantic_results["ids"][0].index(doc_id)
        #     metadata = semantic_results["metadatas"][0][index]
        #     distance = semantic_results["distances"][0][index]

        #     print(
        # rank,
        # metadata["title"],
        # "| distance:",
        # round(distance, 20)
        # )

        # print("======================================")

        keyword_results = self.keyword.search(
            jobs = jobs, 
            query=retrieval_query,
            top_k=20)
        
        # print("\n========== BM25 RANKING ==========")
        # id_to_metadata = {
        #     all_docs["ids"][i]: all_docs["metadatas"][i]
        # for i in range(len(all_docs["ids"]))
        # }
        
        # for rank, (doc_id, score) in enumerate(bm25_results, start=1):
        #     metadata = id_to_metadata[doc_id]
        #     print(
        # rank,
        # metadata["title"],
        # "| score:",
        # round(float(score), 20)
        # )

        print("==================================")

        keyword_ids = [
            doc_id
            for doc_id, score in keyword_results
        ]

        fused = RRF(
            semantic_ids,
            keyword_ids,
            top_k=15
        )

        lookup = {job["id"]: job
                  for job in jobs
                }

        final = []

        seen_job_ids = set()
        seen_postings = set()

        for doc_id, score in fused:
            if doc_id not in lookup:
                continue

            job = lookup[doc_id]

            job_id = job["id"]

            if job_id in seen_job_ids:
                continue

            posting_key = (
                job["title"].strip().lower(),
                job["company"].strip().lower()
            )

            if posting_key in seen_postings:
                continue

            seen_job_ids.add(job_id)
            seen_postings.add(posting_key)

            final.append({
        "score": score,
        "job_id": job_id,
        "title": job["title"],
        "location": job["location"],
        "company": job["company"],
        "tags": job["tags"],
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        "remote": job.get("remote"),
        "text": job["description"]
         })

        final = self.reranker.rerank(
                retrieval_query,
                final,
                top_k=5
        )

        return final

    def __apply_filters(self, jobs, query):
        filtered_jobs = []

        for job in jobs:
            if query.city:
                if not job.get("city"):
                    continue
                if job["city"].lower() != query.city.lower():
                    continue

            if query.state:
                if not job.get("state"):
                    continue
                if job["state"].lower() != query.state.lower():
                    continue

            if query.company:
                if not job.get("company"):
                    continue
                if query.company.lower() not in job["company"].lower():
                    continue

            if query.remote is not None:
                if job.get("remote") != query.remote:
                    continue

            if query.salary_min is not None:
                salary_max = job.get("salary_max")

                if salary_max is None or salary_max < query.salary_min:
                   continue

            if query.salary_max is not None:
                salary_min = job.get("salary_min")

                if salary_min is None or salary_min > query.salary_max:
                    continue

            filtered_jobs.append(job)

        return filtered_jobs
    