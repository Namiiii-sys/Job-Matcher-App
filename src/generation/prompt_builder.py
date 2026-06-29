from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """
You are an AI Career Assistant.

Use ONLY the retrieved job postings to answer.
Never invent companies, salaries or job details.
If no relevant jobs are found, clearly say so.
"""


USER_PROMPT = """
User Query:
{query}

Retrieved Jobs:
{context}

Recommend the best matching jobs and briefly explain why they match.
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ]
)

class PromptBuilder:
    """
    Responsible only for converting retrieved jobs into an llm-ready prompt.
    """

    def __build_context(self, retrieved_jobs : list) -> str:

        context = []
        for idx, job in enumerate(retrieved_jobs, start=1):
          
            job_text = f"""
            Job {idx}
            Title: {job["title"]}
            Company: {job["company"]}
            location: {job["location"]}
            Category: {job["tags"]}
            Salary: {job["salary_min"]}
            Description:{job["text"]}
        """
            
            context.append(job_text.strip())
        return "\n\n".join(context)
    
    def build(self, query: str, retrieved_jobs: list):
        context = self.__build_context(retrieved_jobs)

        return PROMPT.format_messages(
            query=query,
            context=context
        )
        print(PROMPT)
 