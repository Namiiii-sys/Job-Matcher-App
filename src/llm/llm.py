from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()


class GeminiClient:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0.2,
            thinking_budget=1024
        )

    def generate(self, messages, parser):
        structured_llm = self.llm.with_structured_output(
            parser.pydantic_object
        )

        return structured_llm.invoke(messages)


class GroqClient:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=0
        )

    def generate(self, messages, parser):
        structured_llm = self.llm.with_structured_output(
            parser.pydantic_object,
            method="json_mode"
        )

        return structured_llm.invoke(messages)