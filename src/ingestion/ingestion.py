import json
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_Data():
    print("<<Loading the data from jobs_Data.json >>>")
    with open("jobs_Data.json",'r') as f:
        return json.load(f).get("jobs",[])
    

def Chunk_jobs(jobs):
    print("<<<Chunking jobs>>>>")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 800,
        chunk_overlap = 100
    )

    chunks = []
    for job in jobs:
        # Create a rich text block so the AI knows what it's reading
        full_text = f"Title: {job['title']}\nCompany: {job['company']}\n\n{job['description']}"
        
        # Split it into smaller pieces
        text_chunks = splitter.split_text(full_text)
        
        # CRITICAL RAG STEP: Attach metadata to EVERY piece
        for i, text in enumerate(text_chunks):
            chunks.append({
                "id": f"{job['id']}_chunk_{i}",
                "text": text,
                "metadata": {
                    "job_id": job['id'],
                    "title": job['title'],
                    "company": job['company'],
                    "salary_min": job.get('salary_min', 0)
                }
            })
    return chunks