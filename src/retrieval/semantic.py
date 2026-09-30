import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sentence_transformers import SentenceTransformer
import numpy as np
from pathlib import Path
from langsmith import traceable
import numpy as np

load_dotenv()

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
BASE_DIR = Path(__file__).resolve().parents[1]  


class SemanticRetriever:

    def __init__(self):
        self.embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    @traceable(name="Semantic Retrieval")
    def search(
        self,
        jobs,
        semantic_query: str,
        top_k: int = 20
    ):

        if not jobs:
            return []

        texts = [
            f"""
            Title: {job['title']}
            Tags: {job['tags']}
            Description: {job['description']}
            """
            for job in jobs
        ]

        query_embedding = self.embedding_model.encode(
            semantic_query,
            normalize_embeddings=True
        )

        document_embeddings = self.embedding_model.encode(
            texts,
            normalize_embeddings=True
        )

        scores = np.dot(
            document_embeddings,
            query_embedding
        )

        ranked = sorted(
            zip(jobs, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [
            job["id"]
            for job, score in ranked[:top_k]
        ]