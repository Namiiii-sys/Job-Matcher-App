from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from langsmith import traceable

class ContextGuard:

    def __init__(self, use_semantic=False):

        self.use_semantic = use_semantic

        self.suspicious_patterns = [
            "ignore previous instructions",
            "ignore all previous instructions",
            "forget previous instructions",
            "system prompt",
            "developer message",
            "assistant message",
            "reveal your prompt",
            "show your prompt",
            "override",
            "bypass",
            "jailbreak",
            "execute code",
            "tool call"
        ]

    def _rule_based_check(self, document: str) -> bool:
        normalized = document.lower().strip()
        for pattern in self.suspicious_patterns:
            if pattern in normalized:
                return False
    
        return True    

    def _semantic_check(self,document:str) -> bool:
        inputs = self.tokenizer(
            document,
            return_tensors = "pt",
            truncation = True,
            max_length = 512
        )

        with torch.no_grad():
            outputs=self.model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        predicted_class = torch.argmax(
            probabilities
        ).item()

        confidence = probabilities[
            predicted_class
        ].item()

        label = self.model.config.id2label[
            predicted_class
        ]

        is_malcious = (
            label.lower() == "malcious"
        )

        print(
            f"{document[:50]}... -> ",
            f"{label} ({confidence:.4f})"
        )

        return not is_malcious
    
    @traceable(name="Context Guard")
    def filter_jobs(self, jobs):
        safe_jobs = []
        for job in jobs:
            document = job["text"]
            if not self._rule_based_check(document):
                continue

            if self.use_semantic:
                if not self._semantic_check(document):
                    continue
                
            safe_jobs.append(job)

        return safe_jobs