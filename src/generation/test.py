from prompt_builder import PromptBuilder

builder = PromptBuilder()

dummy_jobs = [
    {
        "title": "Backend Engineer",
        "company": "Google",
        "location": "Bangalore",
        "tags": "Backend, Python",
        "salary_min": 2500000,
        "text": "Looking for Backend Engineers with Python, FastAPI, PostgreSQL and Docker."
    },
    {
        "title": "AI Engineer",
        "company": "OpenAI",
        "location": "Remote",
        "tags": "AI, LLM",
        "salary_min": 4000000,
        "text": "Experience with RAG, LangChain, LangGraph, vector databases and LLMs."
    }
]

messages = builder.build(
    query="Looking for Python AI jobs",
    retrieved_jobs=dummy_jobs
)

print(messages)