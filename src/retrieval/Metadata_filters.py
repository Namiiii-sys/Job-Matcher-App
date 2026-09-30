from pydantic import BaseModel

# User Query
#       │
#       ▼
# Prompt
#       │
#       ▼
# Gemini Flash
#       │
#       ▼
# JSON
#       │
#       ▼
# Pydantic
#       │
#       ▼
# Python Dictionary


class QueryFilters(BaseModel):
    semantic_query: str
    location: str | None = None
    company: str | None = None
    remote: bool | None = None
    salary_min: int | None = None
    salary_max: int | None = None