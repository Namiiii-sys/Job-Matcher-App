from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser 
from .schema import RecommendationResponse

RECOMMENDATION_SYSTEM_PROMPT = """
You are an AI Career Assistant.

Use only the provided job postings.
Preserve the exact ranking and order of the retrieved jobs.
Do not rerank, reorder, substitute, omit, or invent jobs.

For each recommendation:
- Explain briefly why the job matches the user's query.
- List only skills supported by the job description.
- Provide 1–3 exact quotes from the job description as evidence.
- Provide 1–5 atomic factual claims that support the reason.
- Each claim must contain exactly one factual statement.
- The reason must be based only on the provided claims.
- Every claim must be supported by the provided evidence.
- Do not infer or invent facts, skills, technologies, salary, benefits,
  experience, responsibilities, or work arrangements.
- Do not combine separate technologies, requirements, or responsibilities
  in one claim using "and".

If fewer relevant jobs are available, return only those jobs.
"""


RECOMMENDATION_USER_PROMPT = """
User Query:
{query}

Retrieved Jobs:
{context}

{format_instructions}
"""

RECOMMENDATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RECOMMENDATION_SYSTEM_PROMPT),
        ("human", RECOMMENDATION_USER_PROMPT),
    ]
)

class RecommendationPromptBuilder:
    """
    Responsible only for converting retrieved jobs into an llm-ready prompt.
    """

    def __init__(self, parser):
        self.parser = parser

    def __build_context(self, retrieved_jobs : list) -> str:

        context = []
        for idx, job in enumerate(retrieved_jobs, start=1):
          
            job_text = f"""
            Job {idx}
            Title: {job["title"]}
            Company: {job["company"]}
            Location: {job["location"]}
            tags: {job["tags"]}
            salary_min: {job["salary_min"]}
            Description:{job["text"]}
        """
            
            context.append(job_text.strip())
        return "\n\n".join(context)
    
    def build(self, query: str, retrieved_jobs: list):
        context = self.__build_context(retrieved_jobs)
        formatted_messsages = RECOMMENDATION_PROMPT.format_messages(
            query=query,
            context=context,
            format_instructions=self.parser.get_format_instructions()

        )
        return formatted_messsages
    
QUERY_SYSTEM_PROMPT = """
You are an expert Query Understanding system.

Your job is to convert a user's search request into structured information.

Rules:
- Do NOT answer the user's question.
- Extract ONLY information explicitly mentioned.
- If a field is absent, return null.
- Keep semantic_query concise by removing filter information such as
  location, company, salary and remote preferences.
- Return the response strictly following the provided format instructions.
"""

QUERY_USER_PROMPT = """
User Query:
{query}

{format_instructions}
"""

QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", QUERY_SYSTEM_PROMPT),
        ("human", QUERY_USER_PROMPT),
    ]
)


class QueryPromptBuilder:
    """
    Converts a user query into a Query Understanding prompt.
    """

    def __init__(self, parser):
        self.parser = parser

    def build(self, query: str):

        return QUERY_PROMPT.format_messages(
            query=query,
            format_instructions=self.parser.get_format_instructions(),
        )