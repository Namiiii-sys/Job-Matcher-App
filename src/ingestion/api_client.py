import json
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Optional
import requests
from bs4 import BeautifulSoup
import os
from dotenv import load_dotenv

load_dotenv()

APP_ID = os.getenv("ADZUNA_APP_ID")
APP_KEY = os.getenv("ADZUNA_APP_KEY")


class Job(BaseModel):
    id: str
    title: str
    company: str 
    location: str = ""
    description: str
    remote: bool = True
    url: str
    tags: List[str] = []
    salary_min: int = 50000
    salary_max: int = 150000

def clean_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def run_fetcher():
    print("Fetching jobs from remotive")
    url = "https://api.adzuna.com/v1/api/jobs/in/search/1"

    try:
        params = {
            "app_id": APP_ID,
            "app_key": APP_KEY,
            "results_per_page": 50,
            "what": "Python",
            "content-type": "application/json"
            }
        
        res = requests.get(url,
            params=params, 
            timeout=10)
        
        res.raise_for_status()
        raw_jobs = res.json().get("results",[])
        print(res.json()["results"][0])

    except Exception as e:
        print("API error aagya:", {e})
        return
    
    formatted_jobs = []
    for raw in raw_jobs:
        # 1. Standardizing and prefix the ID
        job_id = f"adzuna_{raw.get('id')}"

        # 2. Removing white spaces
        title = str(raw.get("title") or "").strip()
        description = clean_html(raw.get("description") or "")
        company = raw["company"]["display_name"]
        
        # 3. Clean the tags list
        tags = [t.strip() for t in raw.get("tags", []) if t.strip()]

        try:
            job_obj = Job(
                id=job_id,
                title=title,
                company=company,
                location=raw.get("location",{}).get("display_name",""),
                description=description,
                url=raw.get("redirect_url", ""),
                tags = [
                    raw.get("category", {}).get("label", "")
                ]
            )
             
            formatted_jobs.append(job_obj.model_dump())

        except Exception as e:
            print(f" >>>> Skipped job {raw.get('id')} due to missing fields. EXACT ERROR: {e} <<<<")

    
    with open("jobs_data.json", "w") as f:
        json.dump({'jobs':formatted_jobs}, f)

        print(json.dumps(raw_jobs[0], indent=4))

    print(f"<<<< Successfully saved {len(formatted_jobs)} clean jobs to jobs_data.json >>>>>")
  


if __name__ == "__main__":
    run_fetcher()

