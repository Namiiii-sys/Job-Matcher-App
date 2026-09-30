from langchain_core.output_parsers import PydanticOutputParser
from .schema import RecommendationResponse, QueryUnderstanding

def recommendation_parser():
    return PydanticOutputParser(
        pydantic_object=RecommendationResponse
    )

def Query_parser():
    return PydanticOutputParser(
        pydantic_object=QueryUnderstanding
    )
