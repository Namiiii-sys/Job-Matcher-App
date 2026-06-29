import os
import chromadb
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pathlib import Path

load_dotenv()

GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
BASE_DIR = Path(__file__).resolve().parents[1]  


class SemanticRetriever:
    def __init__(self):
         
        self.embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=GOOGLE_API_KEY
        )

        self.client = chromadb.PersistentClient(
            path=BASE_DIR/"chroma_db"
        )

        self.collection = self.client.get_collection(
            "job_postings"
        )

    def search(self,query:str, top_k, int=20):
        query_embedding = self.embedding_model.embed_query( query)

        results = self.collection.query(
            query_embeddings = [query_embedding],
            n_results=top_k
        )
        # ================= DEBUG ==================
        print("SEMANTIC SEARCH")
        print(f"Query: {query}\n")

        for i in range(len(results["ids"][0])):
            print(f"Rank {i+1}")

            print(f"Chunk ID : {results['ids'][0][i]}")

            print(f"Distance : {results['distances'][0][i]:.4f}")

            print("Metadata :")
            print(results["metadatas"][0][i])

            print("\nChunk Preview:")

            print(results["documents"][0][i][:350])

            print("\n" + "-"*80)

         # ==========================================

        return results
    
    