import re
from langsmith import traceable


class GroundingVerifier:

    def __init__(self):

        # Common skill aliases.
        self.skill_aliases = {
            "postgres": "postgresql",
            "postgresql": "postgresql",

            "mongo": "mongodb",
            "mongodb": "mongodb",

            "k8s": "kubernetes",
            "kubernetes": "kubernetes",

            "js": "javascript",
            "javascript": "javascript",

            "ts": "typescript",
            "typescript": "typescript",

            "node": "nodejs",
            "nodejs": "nodejs",
            "node.js": "nodejs",

            "react": "react",
            "reactjs": "react",
            "react.js": "react",

            "nextjs": "nextjs",
            "next.js": "nextjs",

            "api": "api",
            "apis": "api",

            # Common formatting variation
            "cloudbased": "cloud based",
        }

        # Normalize aliases once so matching is consistent.
        self.normalized_aliases = {
            self._normalize_phrase(alias, use_aliases=False):
                self._normalize_phrase(canonical, use_aliases=False)
            for alias, canonical in self.skill_aliases.items()
        }

        # Actions that can support a "development" concept.
        self.development_actions = {
            "develop",
            "build",
            "create",
            "implement",
            "maintain",
        }

        # Actions specifically related to design.
        self.design_actions = {
            "design",
            "architect",
        }

    # ==================================================
    # NORMALIZATION
    # ==================================================

    def normalize_word(self, word: str) -> str:
        """
        Normalize one word.

        We intentionally keep plural handling simple:
        services -> service
        systems -> system
        applications -> application

        We avoid aggressive stemming because it can create
        incorrect matches.
        """

        word = word.lower().strip()

        # Development word family
        development_family = {
            "develop",
            "developed",
            "developing",
            "developer",
            "developers",
            "development",
        }

        if word in development_family:
            return "develop"

        # Simple plural normalization
        if len(word) > 3 and word.endswith("s"):
            return word[:-1]

        return word

    def _normalize_phrase(
        self,
        text: str,
        use_aliases: bool = True
    ) -> str:
        """
        Normalize a phrase into a consistent token representation.
        """

        text = text.lower().strip()

        # Normalize punctuation/separators.
        text = re.sub(
            r"[^a-z0-9+#]+",
            " ",
            text
        )

        words = text.split()

        words = [
            self.normalize_word(word)
            for word in words
        ]

        normalized = " ".join(words)

        # Handle compact forms such as:
        # cloudbased -> cloud based
        normalized = re.sub(
            r"\bcloudbased\b",
            "cloud based",
            normalized
        )

        if use_aliases:
            normalized = self.normalized_aliases.get(
                normalized,
                normalized
            )

        return normalized

    def normalize_skill(self, skill: str) -> str:
        return self._normalize_phrase(
            skill,
            use_aliases=True
        )

    def _normalized_text(self, text: str) -> str:
        return self._normalize_phrase(
            text,
            use_aliases=True
        )

    def _tokenize(self, text: str) -> list[str]:
        normalized = self._normalized_text(text)
        return normalized.split()

    # ==================================================
    # PHRASE MATCHING
    # ==================================================

    def _phrase_exists(
        self,
        text_tokens: list[str],
        skill_tokens: list[str]
    ) -> bool:
        """
        Check whether a complete normalized phrase occurs
        in the normalized text.
        """

        if not skill_tokens:
            return False

        skill_length = len(skill_tokens)

        for i in range(
            len(text_tokens) - skill_length + 1
        ):
            if text_tokens[
                i:i + skill_length
            ] == skill_tokens:
                return True

        return False

    # ==================================================
    # CONCEPT MATCHING
    # ==================================================

    def _concept_match(
        self,
        job_text: str,
        skill: str
    ) -> bool:
        """
        Controlled concept matching for cases such as:

        "Backend Development"
        ->
        "develop ... backend services"

        "API Development"
        ->
        "develop ... APIs"

        We intentionally do NOT use broad fuzzy matching.
        """

        normalized_skill = self.normalize_skill(
            skill
        )

        skill_tokens = normalized_skill.split()

        if not skill_tokens:
            return False

        # ----------------------------------------------
        # Development concepts
        # ----------------------------------------------

        has_development = (
            "develop" in skill_tokens
        )

        if has_development:

            target_tokens = [
                token
                for token in skill_tokens
                if token != "develop"
            ]

            if not target_tokens:
                return False

            sentences = re.split(
                r"[.!?\n;]+",
                job_text.lower()
            )

            for sentence in sentences:

                sentence_tokens = self._tokenize(
                    sentence
                )

                if not sentence_tokens:
                    continue

                # Need all target concepts.
                target_present = all(
                    token in sentence_tokens
                    for token in target_tokens
                )

                if not target_present:
                    continue

                # Development action must occur
                # reasonably close to the target.
                for index, token in enumerate(
                    sentence_tokens
                ):

                    if token not in self.development_actions:
                        continue

                    start = max(
                        0,
                        index - 8
                    )

                    end = min(
                        len(sentence_tokens),
                        index + 9
                    )

                    nearby_tokens = sentence_tokens[
                        start:end
                    ]

                    if all(
                        target in nearby_tokens
                        for target in target_tokens
                    ):
                        return True

        # ----------------------------------------------
        # Design concepts
        # ----------------------------------------------

        has_design = (
            "design" in skill_tokens
        )

        if has_design:

            target_tokens = [
                token
                for token in skill_tokens
                if token != "design"
            ]

            if not target_tokens:
                return False

            sentences = re.split(
                r"[.!?\n;]+",
                job_text.lower()
            )

            for sentence in sentences:

                sentence_tokens = self._tokenize(
                    sentence
                )

                if not sentence_tokens:
                    continue

                target_present = all(
                    token in sentence_tokens
                    for token in target_tokens
                )

                if not target_present:
                    continue

                for index, token in enumerate(
                    sentence_tokens
                ):

                    if token not in self.design_actions:
                        continue

                    start = max(
                        0,
                        index - 8
                    )

                    end = min(
                        len(sentence_tokens),
                        index + 9
                    )

                    nearby_tokens = sentence_tokens[
                        start:end
                    ]

                    if all(
                        target in nearby_tokens
                        for target in target_tokens
                    ):
                        return True

        return False

    # ==================================================
    # SKILL VERIFICATION
    # ==================================================

    def check_skill(
        self,
        job_text: str,
        skill: str
    ) -> bool:

        job_tokens = self._tokenize(
            job_text
        )

        skill_tokens = self.normalize_skill(
            skill
        ).split()

        # 1. Exact normalized phrase
        if self._phrase_exists(
            job_tokens,
            skill_tokens
        ):
            return True

        # 2. Controlled concept match
        if self._concept_match(
            job_text,
            skill
        ):
            return True

        if self._proximity_match(
            job_text,
            skill
        ):
            return True

        return False

    @traceable(name="Skill Grounding")
    def verify_skills(
        self,
        job: dict,
        skills: list[str]
    ) -> dict:

        evidence = job["text"]

        supported = []
        unsupported = []

        for skill in skills:

            if self.check_skill(
                evidence,
                skill
            ):
                supported.append(skill)

            else:
                unsupported.append(skill)

        return {
            "supported": supported,
            "unsupported": unsupported
        }

    # ==================================================
    # EVIDENCE VERIFICATION
    # ==================================================

    def check_evidence(
        self,
        job_text: str,
        evidence: str
    ) -> bool:

        normalized_job_text = self._normalized_text(
            job_text
        )

        normalized_evidence = self._normalized_text(
            evidence
        )

        return normalized_evidence in normalized_job_text

    def verify_evidence(
        self,
        job: dict,
        evidence: list[str]
    ) -> dict:

        job_text = job["text"]

        supported = []
        unsupported = []

        for snippet in evidence:

            if self.check_evidence(
                job_text,
                snippet
            ):
                supported.append(snippet)

            else:
                unsupported.append(snippet)

        return {
            "supported": supported,
            "unsupported": unsupported
        }

    def _proximity_match(self, job_text: str, skill: str, max_distance: int = 8) -> bool:

        skill_tokens = self.normalize_skill(skill).split()

        if len(skill_tokens) < 2:
            return False

        sentences = re.split(
            r"[.!?\n;]+",
            job_text.lower()
        )

        for sentence in sentences:

            tokens = self._tokenize(sentence)

            positions = []

            for skill_token in skill_tokens:

                matches = [
                i
                for i, token in enumerate(tokens)
                if token == skill_token
                ]

                if not matches:
                    break

                positions.extend(matches)

        else:

            if positions:
                if max(positions) - min(positions) <= max_distance:
                    return True

        return False