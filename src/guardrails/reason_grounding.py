import re

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from langsmith import traceable


class ReasonGroundingChecker:

    def __init__(
        self,
        model_name="cross-encoder/nli-deberta-v3-base",
        entailment_threshold=0.75,
        contradiction_threshold=0.75,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold

    # ---------------------------------------------------------
    # Basic text normalization
    # ---------------------------------------------------------
    def _normalize_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    # ---------------------------------------------------------
    # Token normalization
    # ---------------------------------------------------------
    def _normalize_tokens(self, text):
        text = self._normalize_text(text)

        # Common technology aliases
        aliases = {
            "amazon web services": "aws",
            "amazon web service": "aws",
            "javascript": "javascript",
            "js": "javascript",
            "typescript": "typescript",
            "ts": "typescript",
            "postgresql": "postgres",
            "postgres": "postgres",
            "mongodb": "mongo",
            "mongo": "mongo",
            "kubernetes": "kubernetes",
            "k8s": "kubernetes",
            "nodejs": "node",
            "node": "node",
            "reactjs": "react",
            "react": "react",
            "nextjs": "next",
            "next": "next",
        }

        # Multi-word aliases must be replaced first
        for phrase, replacement in aliases.items():
            if " " in phrase:
                text = text.replace(phrase, replacement)

        tokens = text.split()

        # Words that don't help determine factual support
        stopwords = {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "be",
            "being",
            "been",
            "for",
            "of",
            "to",
            "with",
            "and",
            "or",
            "in",
            "on",
            "at",
            "as",
            "by",
            "from",
            "that",
            "this",
            "these",
            "those",
            "will",
            "should",
            "would",
            "could",
            "can",
            "may",
        }

        # Claim-framing words
        framing_words = {
            "role",
            "position",
            "job",
            "candidate",
            "developer",
            "requires",
            "require",
            "involves",
            "involve",
            "focuses",
            "focus",
            "responsible",
            "responsibility",
            "responsibilities",
            "experience",
            "experienced",
            "strong",
            "skilled",
            "ideal",
        }

        normalized = []

        for token in tokens:

            if token in stopwords:
                continue

            if token in framing_words:
                continue

            # Simple morphology normalization
            if token.endswith("ing") and len(token) > 5:
                token = token[:-3]

            elif token.endswith("ed") and len(token) > 5:
                token = token[:-2]

            elif token.endswith("es") and len(token) > 5:
                token = token[:-2]

            elif token.endswith("s") and len(token) > 4:
                token = token[:-1]

            normalized.append(token)

        return normalized

    # ---------------------------------------------------------
    # Direct textual / conceptual support
    # ---------------------------------------------------------
    def _direct_support(self, claim, evidence):
        claim_normalized = self._normalize_text(claim)
        evidence_normalized = self._normalize_text(evidence)

        # Exact normalized phrase
        if claim_normalized in evidence_normalized:
            return True

        claim_tokens = self._normalize_tokens(claim)
        evidence_tokens = self._normalize_tokens(evidence)

        if not claim_tokens or not evidence_tokens:
            return False

        evidence_set = set(evidence_tokens)

        matched = sum(
            1
            for token in claim_tokens
            if token in evidence_set
        )

        coverage = matched / len(claim_tokens)

        # Single meaningful concept
        if len(claim_tokens) == 1:
            return coverage == 1.0

        # Strong concept overlap
        return coverage >= 0.70

    # ---------------------------------------------------------
    # Batch NLI check
    # ---------------------------------------------------------
    def _nli_check_batch(self, pairs):
        """
        pairs:
            List of tuples:
            [(claim, evidence), (claim, evidence), ...]

        Returns:
            List of NLI score dictionaries in the same order.
        """

        if not pairs:
            return []

        claims = [claim for claim, evidence in pairs]
        evidences = [evidence for claim, evidence in pairs]

        inputs = self.tokenizer(
            evidences,
            claims,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        probabilities = torch.softmax(outputs.logits, dim=-1)

        results = []

        for probability_row in probabilities:
            scores = {
                self.model.config.id2label[i].lower():
                probability_row[i].item()
                for i in range(len(probability_row))
            }

            results.append(
                {
                    "entailment": scores.get("entailment", 0.0),
                    "contradiction": scores.get("contradiction", 0.0),
                    "neutral": scores.get("neutral", 0.0),
                }
            )

        return results

    # ---------------------------------------------------------
    # Single NLI check
    # ---------------------------------------------------------
    def _nli_check(self, claim, evidence):
        """
        Kept for compatibility with any existing code that
        may call _nli_check directly.

        Internally uses the same batching implementation.
        """
        return self._nli_check_batch(
            [(claim, evidence)]
        )[0]

    # ---------------------------------------------------------
    # Claim verification
    # ---------------------------------------------------------
    def _check_claim(self, claim, evidence):
        # First: deterministic textual/conceptual support
        if self._direct_support(claim, evidence):
            return {
                "status": "supported",
                "score": 1.0,
                "evidence": evidence,
                "method": "direct",
            }

        # Otherwise: NLI
        result = self._nli_check(claim, evidence)

        return {
            "entailment": result["entailment"],
            "contradiction": result["contradiction"],
            "neutral": result["neutral"],
            "method": "nli",
        }

    # ---------------------------------------------------------
    # Verify all claims against all evidence
    # ---------------------------------------------------------
    @traceable(name="Reason Grounding")
    def verify_claims(self, claims, evidence):

        if not claims or not evidence:
            return {
                "grounded": False,
                "average_claim_score": 0.0,
                "support_rate": 0.0,
                "claims": [],
                "supported_claims": [],
                "uncertain_claims": [],
                "contradicted_claims": [],
            }

        verified = []

        # -----------------------------------------------------
        # Step 1:
        # Find claims that have direct support.
        # These claims do not need NLI inference.
        # -----------------------------------------------------
        direct_supports = {}
        nli_pairs = []

        for claim_index, claim in enumerate(claims):

            direct_evidence = None

            for evidence_item in evidence:
                if self._direct_support(claim, evidence_item):
                    direct_evidence = evidence_item
                    break

            if direct_evidence is not None:
                direct_supports[claim_index] = direct_evidence
                continue

            # -------------------------------------------------
            # This claim needs NLI against every evidence item.
            # Add every pair to one global batch.
            # -------------------------------------------------
            for evidence_item in evidence:
                nli_pairs.append(
                    (
                        claim_index,
                        claim,
                        evidence_item,
                    )
                )

        # -----------------------------------------------------
        # Step 2:
        # Batch all NLI pairs in ONE model forward pass.
        # -----------------------------------------------------
        raw_pairs = [
            (claim, evidence_item)
            for _, claim, evidence_item in nli_pairs
        ]

        nli_results = self._nli_check_batch(raw_pairs)

        # -----------------------------------------------------
        # Step 3:
        # Store the best NLI result for each claim.
        # -----------------------------------------------------
        best_results = {}

        for pair_info, result in zip(nli_pairs, nli_results):

            claim_index, claim, evidence_item = pair_info

            if claim_index not in best_results:
                best_results[claim_index] = {
                    "best_entailment": None,
                    "best_contradiction": None,
                }

            current = best_results[claim_index]

            # Best entailment
            if (
                current["best_entailment"] is None
                or result["entailment"]
                > current["best_entailment"]["score"]
            ):
                current["best_entailment"] = {
                    "score": result["entailment"],
                    "evidence": evidence_item,
                }

            # Best contradiction
            if (
                current["best_contradiction"] is None
                or result["contradiction"]
                > current["best_contradiction"]["score"]
            ):
                current["best_contradiction"] = {
                    "score": result["contradiction"],
                    "evidence": evidence_item,
                }

        # -----------------------------------------------------
        # Step 4:
        # Reconstruct the exact same verification logic.
        # -----------------------------------------------------
        for claim_index, claim in enumerate(claims):

            # ---------------------------------------------
            # Directly supported
            # ---------------------------------------------
            if claim_index in direct_supports:

                verified.append(
                    {
                        "claim": claim,
                        "status": "supported",
                        "score": 1.0,
                        "evidence": direct_supports[claim_index],
                    }
                )

                continue

            # ---------------------------------------------
            # NLI result
            # ---------------------------------------------
            current = best_results[claim_index]

            best_entailment = current["best_entailment"]
            best_contradiction = current["best_contradiction"]

            if (
                best_contradiction["score"]
                >= self.contradiction_threshold
                and best_contradiction["score"]
                > best_entailment["score"]
            ):
                status = "contradicted"
                score = best_contradiction["score"]
                supporting_evidence = best_contradiction["evidence"]

            elif (
                best_entailment["score"]
                >= self.entailment_threshold
            ):
                status = "supported"
                score = best_entailment["score"]
                supporting_evidence = best_entailment["evidence"]

            else:
                status = "uncertain"
                score = best_entailment["score"]
                supporting_evidence = best_entailment["evidence"]

            verified.append(
                {
                    "claim": claim,
                    "status": status,
                    "score": score,
                    "evidence": supporting_evidence,
                }
            )

        # -----------------------------------------------------
        # Metrics
        # -----------------------------------------------------
        supported = [
            item
            for item in verified
            if item["status"] == "supported"
        ]

        uncertain = [
            item
            for item in verified
            if item["status"] == "uncertain"
        ]

        contradicted = [
            item
            for item in verified
            if item["status"] == "contradicted"
        ]

        all_scores = [
            item["score"]
            for item in verified
        ]

        average_claim_score = (
            sum(all_scores) / len(all_scores)
            if all_scores
            else 0.0
        )

        support_rate = (
            len(supported) / len(claims)
            if claims
            else 0.0
        )

        grounded = (
            len(contradicted) == 0
            and support_rate >= 0.80
        )

        return {
            "grounded": grounded,
            "average_claim_score": average_claim_score,
            "support_rate": support_rate,
            "claims": verified,
            "supported_claims": supported,
            "uncertain_claims": uncertain,
            "contradicted_claims": contradicted,
        }