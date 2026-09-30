from main import run_pipeline
import time

queries = [
    "Python backend developer with FastAPI"
]

for query in queries:
    start = time.perf_counter()
    result = run_pipeline(query)
    latency = time.perf_counter() - start

    print(f"\n{query}")
    print(f"Latency: {latency:.2f}s")

    for i, job in enumerate(result["jobs"][:5], 1):
        relevant = input(f"{i}. {job['title']} — relevant? [y/n]: ")
        print("Relevant" if relevant.lower() == "y" else "Not relevant")