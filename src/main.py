from retrieval.hybrid_orchestrator import HybridRetriever

retriever = HybridRetriever()

results = retriever.search(
    "Cloud engineering"
)

print(f"Retrieved {len(results)} jobs\n")

for i, job in enumerate(results, start=1):
    print(f"Rank: {i}")
    print(f"Title: {job['title']}")
    print(f"Company: {job['company']}")
    print(f"RRF Score: {job['score']:.4f}")
    print("\nPreview:")
    print(job["text"][:200])
    print()