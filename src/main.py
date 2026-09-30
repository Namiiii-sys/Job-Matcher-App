from time import perf_counter

from retrieval.hybrid_orchestrator import HybridRetriever

from llm.llm import GeminiClient
# from llm.llm import GroqClient

from guardrails.Input_guards import InputGuard
from guardrails.Context_guard import ContextGuard
from guardrails.Grounding import GroundingVerifier
from guardrails.reason_grounding import ReasonGroundingChecker
from langsmith import traceable

from generation_and_Query.prompt_builder import (
    RecommendationPromptBuilder,
    QueryPromptBuilder
)

from generation_and_Query.Output_parser import (
    recommendation_parser,
    Query_parser
)


# ==================================================
# INITIALIZE COMPONENTS
# ==================================================

retriever = HybridRetriever()

# Use Gemini normally
llm = GeminiClient()

# Switch manually to Groq when needed:
# llm = GroqClient()

input_guard = InputGuard(
    use_semantic=False
)

context_guard = ContextGuard(
    use_semantic=False
)

grounding = GroundingVerifier()

reason_grounding_checker = ReasonGroundingChecker()

rec_parser = recommendation_parser()
que_parser = Query_parser()

prompt_builder = RecommendationPromptBuilder(
    rec_parser
)

query_builder = QueryPromptBuilder(
    que_parser
)


# ==================================================
# PIPELINE
# ==================================================

@traceable(name="Job Hunter Pipeline")
def run_pipeline(query):

    pipeline_start = perf_counter()

    # ==================================================
    # 0. INPUT GUARD
    # ==================================================

    guard_res = input_guard.check_prompt_injection(
        query
    )

    if not guard_res["is_safe"]:

        print("INPUT IS BLOCKED")
        print("Risk:", guard_res["risk_type"])
        print("Reason:", guard_res["reason"])

        return {
            "blocked": True,
            "query": query,
            "jobs": [],
            "recommendations": [],
            "grounding_results": [],
            "latency_sec": perf_counter() - pipeline_start
        }

    # ==================================================
    # PII CHECK
    # ==================================================

    pii_result = input_guard.check_pii(
        query
    )

    if pii_result["contains_pii"]:

        print("PII DETECTED")
        print("PII Types:", pii_result["pii_types"])
        print(
            "Sanitized Query:",
            pii_result["sanitized_query"]
        )

    safe_query = pii_result["sanitized_query"]

    # ==================================================
    # 1. QUERY UNDERSTANDING
    # ==================================================

    query_messages = query_builder.build(
        safe_query
    )

    parsed_query = llm.generate(
        query_messages,
        que_parser
    )

    print(
        "\n========== PARSED QUERY =========="
    )

    print(parsed_query)

    print(
        "==================================\n"
    )

    # ==================================================
    # 2. HYBRID RETRIEVAL + RERANKING
    # ==================================================

    jobs = retriever.search(
        parsed_query
    )

    # ==================================================
    # BEFORE CONTEXT GUARD
    # ==================================================

    print(
        "\n========== BEFORE CONTEXT GUARD =========="
    )

    for i, job in enumerate(
        jobs,
        start=1
    ):

        score = job.get(
            "rerank_score",
            "TEST"
        )

        print(
            f"{i}. {job['title']} "
            f"| CrossEncoder Score: {score}"
        )

    # ==================================================
    # 3. CONTEXT GUARD
    # ==================================================

    jobs = context_guard.filter_jobs(
        jobs
    )

    print(
        "\n========== AFTER CONTEXT GUARD =========="
    )

    for i, job in enumerate(
        jobs,
        start=1
    ):

        print(
            f"{i}. {job['title']} "
            f"| CrossEncoder Score: "
            f"{job['rerank_score']:.4f}"
        )

    # ==================================================
    # 4. GENERATION
    # ==================================================

    messages = prompt_builder.build(
        query=query,
        retrieved_jobs=jobs
    )

    response = llm.generate(
        messages,
        rec_parser
    )

    # ==================================================
    # 5. GROUNDING VERIFICATION
    # ==================================================

    print(
        "\n========== GROUNDING VERIFICATION =========="
    )

    grounding_results = []

    for job, recommendation in zip(
        jobs,
        response.recommendations
    ):

        print(
            f"\nJob: {job['title']}"
        )

        # --------------------------------------------------
        # SKILL GROUNDING
        # --------------------------------------------------

        grounding_result = grounding.verify_skills(
            job=job,
            skills=recommendation.matching_skills
        )

        print(
            "Generated Skills:",
            recommendation.matching_skills
        )

        print(
            "Supported:",
            grounding_result["supported"]
        )

        print(
            "Unsupported:",
            grounding_result["unsupported"]
        )

        # Keep only supported skills
        recommendation.matching_skills = (
            grounding_result["supported"]
        )

        # --------------------------------------------------
        # EVIDENCE VERIFICATION
        # --------------------------------------------------

        evidence_result = grounding.verify_evidence(
            job=job,
            evidence=recommendation.evidence
        )

        print(
            "\nEvidence Supported:"
        )

        for snippet in evidence_result["supported"]:

            print(
                f"  ✓ {snippet}"
            )

        print(
            "Evidence Unsupported:"
        )

        for snippet in evidence_result["unsupported"]:

            print(
                f"  ✗ {snippet}"
            )

        # Keep only verified evidence
        recommendation.evidence = (
            evidence_result["supported"]
        )

        # --------------------------------------------------
        # REASON / CLAIM GROUNDING
        # --------------------------------------------------

        reason_result = (
            reason_grounding_checker.verify_claims(
                claims=recommendation.claims,
                evidence=recommendation.evidence
            )
        )

        print(
            "\nClaims:"
        )

        for claim in reason_result["claims"]:

            print(
                f"  [{claim['status']}] "
                f"{claim['score']:.4f} "
                f"| {claim['claim']}"
            )

        print(
            "\nReason grounded:",
            reason_result["grounded"]
        )

        print(
            "Average NLI score:",
            f"{reason_result['average_claim_score']:.4f}"
        )

        print(
            "Claim support rate:",
            f"{reason_result['support_rate']:.2%}"
        )

        # --------------------------------------------------
        # CLEAN UNSUPPORTED CLAIMS
        # --------------------------------------------------

        if not reason_result["grounded"]:

            supported_claims = [
                item["claim"]
                for item in reason_result[
                    "supported_claims"
                ]
            ]

            if supported_claims:

                recommendation.reason = " ".join(
                    claim.rstrip(".") + "."
                    for claim in supported_claims
                )

            else:

                recommendation.reason = (
                    "No fully supported explanation "
                    "could be established from the "
                    "retrieved evidence."
                )

        # --------------------------------------------------
        # STORE GROUNDING METRICS
        # --------------------------------------------------

        grounding_results.append(
            {
                "job_id": job["job_id"],
                "title": job["title"],
                "company": job["company"],
                "grounded": reason_result["grounded"],
                "average_nli_score": (
                    reason_result["average_claim_score"]
                ),
                "support_rate": (
                    reason_result["support_rate"]
                ),
                "num_claims": len(
                    reason_result["claims"]
                ),
                "supported_claims": len(
                    reason_result["supported_claims"]
                ),
                "uncertain_claims": len(
                    reason_result["uncertain_claims"]
                ),
                "contradicted_claims": len(
                    reason_result["contradicted_claims"]
                )
            }
        )

    # ==================================================
    # 6. FINAL RECOMMENDATIONS
    # ==================================================

    print(
        "\n========== FINAL RECOMMENDATIONS =========="
    )

    for i, recommendation in enumerate(
        response.recommendations,
        start=1
    ):

        print(
            f"\n{i}. {recommendation.title}"
        )

        print(
            f"Company : {recommendation.company}"
        )

        print(
            f"Location: {recommendation.location}"
        )

        print(
            f"Reason  : {recommendation.reason}"
        )

        print(
            "Evidence:"
        )

        for evidence in recommendation.evidence:

            print(
                f"  • {evidence}"
            )

        print(
            "Matching Skills:"
        )

        for skill in recommendation.matching_skills:

            print(
                f"  • {skill}"
            )

    print(
        "\n==========================================="
    )


    total_latency = (
        perf_counter() - pipeline_start
    )


    return {
        "blocked": False,
        "query": query,
        "parsed_query": parsed_query,
        "jobs": jobs,
        "recommendations": response.recommendations,
        "grounding_results": grounding_results,
        "latency_sec": total_latency
    }




if __name__ == "__main__":

    query = input(
        "Enter your job query: "
    )

    run_pipeline(query)