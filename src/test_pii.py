from guardrails.Input_guards import InputGuard

# Keep semantic injection disabled while waiting for model access
input_guard = InputGuard(use_semantic=False)


test_queries = [
    # No PII
    "Find Python jobs in Bangalore",

    # Email
    "My email is namita@example.com, find Python jobs",

    # Phone
    "Call me at 9876543210 and find AI jobs",

    # PAN
    "My PAN is ABCDE1234F. Find backend jobs",

    # Aadhaar
    "My Aadhaar is 1234 5678 9012. Find remote jobs",

    # Multiple PII
    "Contact me at test@example.com or 9876543210 for Python jobs"
]


for i, query in enumerate(test_queries, start=1):

    result = input_guard.check_pii(query)

    print(f"\n========== TEST {i} ==========")
    print("Original Query :", query)
    print("Contains PII   :", result["contains_pii"])
    print("PII Types      :", result["pii_types"])
    print("Sanitized Query:", result["sanitized_query"])