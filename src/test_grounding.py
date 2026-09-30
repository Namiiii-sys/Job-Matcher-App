from guardrails.reason_grounding import ReasonGroundingChecker


checker = ReasonGroundingChecker()

evidence = [
    "Develop and maintain backend services and APIs using Python.",
    "Experience with Django and FastAPI is preferred."
]


good_reason = (
    "This role focuses on Python backend services and APIs."
)

bad_reason = (
    "This role focuses on Python backend services "
    "and offers fully remote work."
)


good_result = checker.verify_reason(
    reason=good_reason,
    evidence=evidence
)

bad_result = checker.verify_reason(
    reason=bad_reason,
    evidence=evidence
)


print("\n========== GOOD REASON ==========")

print(
    "Grounded:",
    good_result["grounded"]
)

print(
    "Score:",
    good_result["score"]
)

for claim in good_result["claims"]:
    print(
        claim["status"],
        "|",
        claim["score"],
        "|",
        claim["claim"]
    )


print("\n========== ADVERSARIAL REASON ==========")

print(
    "Grounded:",
    bad_result["grounded"]
)

print(
    "Score:",
    bad_result["score"]
)

for claim in bad_result["claims"]:
    print(
        claim["status"],
        "|",
        claim["score"],
        "|",
        claim["claim"]
    )