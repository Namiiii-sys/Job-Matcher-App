from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()


class CrossEncoderReranker:
    def __init__(self):
        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    @traceable(name="CrossEncoder Reranking")
    def rerank(
        self,
        query : str,
        jobs : list,
        top_k : int = 5
    ):
        
        if not jobs:
            return []
        
        # creating one query-job pair for every candidate
        pairs = []

        for job in jobs:
            job_text =  f"""
            Title: {job['title']}
            Tags: {job['tags']}
            Description: {job['text']}
            """

            pairs.append(
                [query,job_text]
            )

        scores = self.model.predict(pairs)

        scored_jobs = []

        # Attach each score to its original job dictionary.

        for job, score in zip(jobs,scores):
            scored_job = job.copy()
            scored_job["rerank_score"] = float(score)
            scored_jobs.append(scored_job)
            print(f"{job['title']} -> {score:.4f}")

         # Higher cross-encoder score = more relevant.

        scored_jobs.sort(
             key=lambda job: job["rerank_score"],
             reverse=True
        )

        return scored_jobs[:top_k]
