from ingestion import load_Data, Chunk_jobs

jobs = load_Data()
chunks = Chunk_jobs(jobs)

print(f"Total chunks: {len(chunks)}\n")

for i, chunk in enumerate(chunks[:10], start=1):
    print("=" * 80)
    print(f"Chunk {i}")
    print(f"ID: {chunk['id']}")
    print(f"Metadata: {chunk['metadata']}")
    print("\nText:")
    print(chunk["text"])