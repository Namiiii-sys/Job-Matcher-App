from pydantic import BaseModel, Field, field_validator
from typing import List, Optional

#  Recommendations wali Class

class JobRecommendations(BaseModel):
    title: str
    company: str
    location: str
    city: str | None = None
    state: str | None = None
    reason: str
    claims: List[str] = Field(
        min_length=1,
        max_length=5
    )
    matching_skills: List[str]
    evidence: List[str] = Field(
        min_length=1,
        max_length=3
    )

    @field_validator("evidence", mode="before")
    @classmethod


    def clean_evidence(cls, value):

        if not isinstance(value, list):
            return value

        cleaned = []

        for item in value:

            if not isinstance(item, str):
                continue

            item = item.strip()

            # Remove empty evidence items
            if not item:
                continue

            # Remove accidental wrapping quotes
            if (
                len(item) >= 2
                and item[0] == '"'
                and item[-1] == '"'
            ):
                item = item[1:-1].strip()

            if item:
                cleaned.append(item)

        # Keep at most 3 evidence snippets
        return cleaned[:3]
 

class RecommendationResponse(BaseModel):
    recommendations: List[JobRecommendations] = Field(
        min_length=0,
        max_length=5)
    
#  Query Understanding wali class

class QueryUnderstanding(BaseModel):
    semantic_query: str

    city: str | None = None
    state: str | None = None
    company: Optional[str] = None

    remote: Optional[bool] = None

    salary_min: Optional[int] = None
    salary_max: Optional[int] = None

    skills: Optional[List[str]] = None

    