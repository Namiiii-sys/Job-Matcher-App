import json
import os
from time import sleep
from typing import List

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pydantic import BaseModel
from langsmith import traceable


load_dotenv()

APP_ID = os.getenv("ADZUNA_APP_ID")
APP_KEY = os.getenv("ADZUNA_APP_KEY")

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/in/search/1"

RETRYABLE_STATUS_CODES = {
    429,  # Too Many Requests
    500,
    502,
    503,
    504,
}


class Job(BaseModel):
    id: str
    title: str
    company: str
    location: str = ""
    city: str | None = None
    state: str | None = None
    description: str
    remote: bool | None = None
    url: str
    tags: List[str] = []
    salary_min: int | None = None
    salary_max: int | None = None
    source: str = "adzuna"
    document_type: str = "job_posting"
    created_at: str = ""


def clean_html(html: str) -> str:
    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    return soup.get_text(
        separator=" ",
        strip=True
    )


def _request_jobs(params: dict) -> dict:
    """
    Make an Adzuna request with retries for
    temporary failures / rate limits.
    """

    for attempt in range(3):

        res = requests.get(
            ADZUNA_URL,
            params=params,
            timeout=10
        )

        if res.status_code in RETRYABLE_STATUS_CODES:

            if attempt < 2:
                print(
                    f"Adzuna temporarily unavailable "
                    f"({res.status_code}). "
                    f"Retrying..."
                )

                sleep(2 ** attempt)
                continue

        res.raise_for_status()

        return res.json()

    raise RuntimeError(
        "Adzuna request failed after 3 attempts."
    )


def _format_job(raw: dict) -> Job | None:
    """
    Convert one raw Adzuna job into our Job schema.
    """

    job_id = raw.get("id")

    if not job_id:
        return None

    title = str(
        raw.get("title") or ""
    ).strip()

    description = clean_html(
        raw.get("description") or ""
    )

    company = raw.get(
        "company",
        {}
    ).get(
        "display_name",
        ""
    )

    location_data = raw.get(
        "location",
        {}
    )

    location_display = location_data.get(
        "display_name",
        ""
    )

    location_area = location_data.get(
        "area",
        []
    )

    city = (
        location_area[-1]
        if len(location_area) >= 2
        else None
    )

    state = (
        location_area[-2]
        if len(location_area) >= 3
        else None
    )

    return Job(
        id=f"adzuna_{job_id}",
        title=title,
        company=company,
        location=location_display,
        city=city,
        state=state,
        description=description,
        url=raw.get(
            "redirect_url",
            ""
        ),
        salary_min=raw.get(
            "salary_min"
        ),
        salary_max=raw.get(
            "salary_max"
        ),
        tags=[
            raw.get(
                "category",
                {}
            ).get(
                "label",
                ""
            )
        ],
        created_at=raw.get(
            "created",
            ""
        )
    )


def run_fetcher():
    """
    Batch fetcher used for creating a local snapshot/debug corpus.
    """

    print("Fetching jobs......")

    search_queries = [
        "software engineer",
        "backend developer",
        "full stack developer",
        "data engineer",
        "data scientist",
        "machine learning engineer",
        "AI engineer",
        "cloud engineer"
    ]

    all_raw_jobs = {}

    for query in search_queries:

        print(
            f"Fetching: {query}"
        )

        try:

            params = {
                "app_id": APP_ID,
                "app_key": APP_KEY,
                "what": query,
                "results_per_page": 50,
            }

            data = _request_jobs(
                params
            )

            raw_jobs = data.get(
                "results",
                []
            )

            for raw in raw_jobs:

                job_id = raw.get(
                    "id"
                )

                if job_id:
                    all_raw_jobs[job_id] = raw

            print(
                f"  → {len(raw_jobs)} jobs found"
            )

        except Exception as e:

            print(
                f"  → API error for "
                f"'{query}': {e}"
            )

    print(
        f"\nTotal unique jobs collected: "
        f"{len(all_raw_jobs)}"
    )

    formatted_jobs = []

    for raw in all_raw_jobs.values():

        try:

            job_obj = _format_job(
                raw
            )

            if job_obj is not None:
                formatted_jobs.append(
                    job_obj.model_dump()
                )

        except Exception as e:

            print(
                f">>>> Skipped job "
                f"{raw.get('id')} "
                f"due to error: {e} <<<<"
            )

    with open(
        "jobs_data.json",
        "w"
    ) as f:

        json.dump(
            {
                "jobs": formatted_jobs
            },
            f
        )

    print(
        f"<<<< Successfully saved "
        f"{len(formatted_jobs)} clean jobs "
        f"to jobs_data.json >>>>>"
    )

    return formatted_jobs

@traceable(name="Adzuna Fetch")
def fetch_live_jobs(
    search_term: str,
    results_per_page: int = 50
):
    """
    Fetch fresh jobs from Adzuna for the current user query.
    """

    params = {
        "app_id": APP_ID,
        "app_key": APP_KEY,
        "what": search_term,
        "results_per_page": results_per_page,
    }

    data = _request_jobs(
        params
    )

    raw_jobs = data.get(
        "results",
        []
    )

    live_jobs = []

    for raw in raw_jobs:

        try:

            job_obj = _format_job(
                raw
            )

            if job_obj is not None:
                live_jobs.append(
                    job_obj.model_dump()
                )

        except Exception as e:

            print(
                f">>>> Skipped live job "
                f"{raw.get('id')} "
                f"due to error: {e} <<<<"
            )

    return live_jobs


if __name__ == "__main__":

    jobs = fetch_live_jobs(
        "python backend developer"
    )

    print(
        f"Live jobs fetched: "
        f"{len(jobs)}"
    )

    for job in jobs[:3]:

        print(
            job["title"]
        )

        print(
            job["company"]
        )

        print(
            "---"
        )