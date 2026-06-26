import json
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import List, Optional
import requests


class Job(BaseModel):
    id: str
    title: str
    company: str 
    description: str
    remote: bool = True
    url: str
    tags: List[str] = []
    salary_min: int = 50000
    salary_max: int = 150000


def run_fetcher():
    print("Fetching jobs from remotive")
    url = "https://remotive.com/api/remote-jobs"

    try:
        res = requests.get(url,params={"limit":20}, timeout=10)
        res.raise_for_status()
        raw_jobs = res.json().get("jobs",[])
    except Exception as e:
        print("API error aagya:", {e})
        return
    
    formatted_jobs = []
    for raw in raw_jobs:
        # 1. Standardizing and prefix the ID
        job_id = f"remotive_{raw.get('id')}"

        # 2. Removing white spaces
        title = str(raw.get("title") or "").strip()
        description = str(raw.get("description") or "").strip()
        company = str(raw.get("company_name") or "").strip()
        
        # 3. Clean the tags list
        tags = [t.strip() for t in raw.get("tags", []) if t.strip()]

        try:
            job_obj = Job(
                id=job_id,
                title=title,
                company=company,
                description=description,
                url=raw.get("url", ""),
                tags=tags

            )
             
            formatted_jobs.append(job_obj.model_dump())

        except Exception as e:
            print(f" >>>> Skipped job {raw.get('id')} due to missing fields. EXACT ERROR: {e} <<<<")

    
    with open("jobs_data.json", "w") as f:
        json.dump({'jobs':formatted_jobs}, f)

    print(f"<<<< Successfully saved {len(formatted_jobs)} clean jobs to jobs_data.json >>>>>")
  

if __name__ == "__main__":
    run_fetcher()