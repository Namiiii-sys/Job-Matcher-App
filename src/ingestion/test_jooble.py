import requests

url = "https://api.hopinjobs.com/api/jobs"

response = requests.get(url, timeout=30)

print("Status:", response.status_code)

data = response.json()

print("Response keys:", data.keys())

jobs = data.get("jobs", [])

print("Total jobs returned:", len(jobs))

for i, job in enumerate(jobs[:5], 1):
    print("\n" + "=" * 70)
    print(f"JOB {i}")

    print("Title:", job.get("title"))
    print("Company:", job.get("company"))
    print("Location:", job.get("location"))
    print("Industry:", job.get("industry"))
    print("Role type:", job.get("role_type"))
    print("Work type:", job.get("work_type"))
    print("Posted:", job.get("posted_at"))
    print("Active:", job.get("is_active"))

    description = job.get("description", "")

    print("Description length:", len(description))
    print("Description:")
    print(description[:1500])