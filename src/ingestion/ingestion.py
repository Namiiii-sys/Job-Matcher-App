import json
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path
import traceback
import os
from datetime import datetime, timezone 
#               chunks
#                 │
#                 ▼
#        Create/Open Chroma Collection
#                 │
#                 ▼
#         Count existing documents
#                 │
#                 ▼
#           Already indexed?
#                 │
#      ┌──────────┴─────────────┐
#      │  Yes                   │ No
#      ▼                        ▼
#    Return            Generate embeddings
#                               │
#                               ▼
#                      Upsert into Chroma


BASE_DIR = Path(__file__).resolve().parents[1]  

load_dotenv()
google_api_key = os.getenv("GEMINI_API_KEY")


def load_Data():
    print("<<Loading the data from jobs_Data.json >>>")
    with open("jobs_Data.json",'r') as f:
        return json.load(f).get("jobs",[])
    

def Chunk_jobs(jobs):
    print("<<< Chunking jobs >>>>")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 100
    )

    chunks = []
    for job in jobs:
        full_text = f"""
        Title: {job['title']}
        Company: {job['company']}
        Remote: {job.get('remote')}
        tags: {", ".join(job.get("tags",[]))}
        salary_min: {job['salary_min']}
        location: {job['location']}
        Description: {job['description']}"""
        
        # Spliting it into smaller pieces
        text_chunks = splitter.split_text(full_text)
        
        for i, text in enumerate(text_chunks):
            chunks.append({
                "id": f"{job['id']}_chunk_{i}",
                "text": text,
                "metadata": {
                    # << Source >> #
                    "source": job['source'],
                    "source_url": job['url'],
                    "document_type": job["document_type"],
                    # << time >> #
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                    "created_at": job['created_at'],
                    # << job >> #
                    "job_id": job['id'],
                    "title": job['title'],
                    "company": job['company'],
                    "location": job['location'],
                    "city": job.get("city") or "",
                    "state": job.get("state") or "",
                    "salary_min": job.get('salary_min', 0),
                    "salary_max": job.get('salary_min', 0),
                    "remote": job.get("remote", None),
                    "tags": job["tags"],
                    # << chunk >> #
                    "chunk_index": i,
                }
            })
    return chunks


def store_in_chroma(chunks):
    try:
        print("Storing data chunks in chromadb using gemini embeddings...")
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=google_api_key
        )        

        client = chromadb.PersistentClient(path=BASE_DIR/"chroma_db")
        collection = client.get_or_create_collection(
             name="job_postings",
        )
        expected = len(chunks)
        existing = collection.count()

        if existing == expected:
            print("Everything already indexed.")
            return
        
        ids = [c["id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        print("length of documents: ",expected)
        print("Collection count: ",existing)

        vectors = embeddings.embed_documents(documents)
        
        # print("Before upsert")
        # print("\nMetadata before upsert:")
        # print(metadatas[0])
        collection.upsert(
             ids=ids,
             documents=documents,
             embeddings=vectors,
             metadatas=metadatas
        )
        print("Successfully vectorized with Gemini and saved to ChromaDB!")
        # # ---------------- VALIDATION ----------------

        # sample = collection.get(
        #     ids=[ids[0]],
        #     include=["metadatas", "documents"]
        # )
        # print("\n========== STORED CHROMA DOCUMENT ==========\n")
        # print("Metadata:")
        # print(sample["metadatas"][0])
        # print("\nDocument:")
        # print(sample["documents"][0][:400])
        # print("\n============================================")
    except Exception as e:
        traceback.print_exc()
    
def run_ingestion():
    jobs = load_Data()
    chunks = Chunk_jobs(jobs)
    store_in_chroma(chunks)
    
    # for i, chunk in enumerate(chunks[:10], start=1):
    #     print("=" * 80)
    #     print(f"Chunk {i}")
    #     print(f"ID: {chunk['id']}")
    #     print(f"Metadata: {chunk['metadata']}")
    #     print("\nText:")
    #     print(chunk["text"])

if __name__ == "__main__":
        run_ingestion()

