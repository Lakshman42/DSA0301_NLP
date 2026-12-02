"""
Hallucination and Faithfulness Filter Component for CorrectRAG.
Performs fine-grained groundedness verification between generated responses and retrieved context.
"""

from typing import List, Dict, Any, Tuple
import time
import re
from pydantic import BaseModel, Field
from app.pipeline.dag_engine import Component
from app.pipeline.components import Document


class SentenceVerification(BaseModel):
    sentence_idx: int
    sentence: str
    is_grounded: bool
    confidence: float
    supporting_doc_id: str = "None"
    evidence_snippet: str = "No direct evidence found in context."


class FilterResult(BaseModel):
    is_hallucinated: bool
    groundedness_score: float
    sentence_verifications: List[SentenceVerification]
    original_text: str
    filtered_text: str
    hallucination_summary: str


class HallucinationAndFaithfulnessFilter(Component):
    """
    Sentence-level groundedness checker that filters out fabricated or ungrounded claims.
    """
    name = "HallucinationAndFaithfulnessFilter"
    component_type = "hallucination_filter"

    def __init__(self, groundedness_threshold: float = 0.65):
        self.groundedness_threshold = groundedness_threshold

    def split_into_sentences(self, text: str) -> List[str]:
        # Split on sentence terminals while avoiding decimal numbers
        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 10]
        return sentences if sentences else [text.strip()]

    def verify_sentence(self, sentence: str, documents: List[Document]) -> SentenceVerification:
        s_words = set(re.findall(r"\b\w{3,}\b", sentence.lower()))
        best_doc_id = "None"
        best_score = 0.0
        best_snippet = "No direct evidence found in context."

        for doc in documents:
            doc_text = f"{doc.title} {doc.content}".lower()
            doc_words = set(re.findall(r"\b\w{3,}\b", doc_text))
            
            if not s_words:
                continue

            overlap = len(s_words & doc_words) / len(s_words)
            if overlap > best_score:
                best_score = overlap
                best_doc_id = doc.id
                # Extract best matching snippet from doc content
                doc_sentences = doc.content.split(". ")
                matching_snippet = doc_sentences[0] if doc_sentences else doc.content[:120]
                best_snippet = f"Matched {doc.id} ({doc.title}): '{matching_snippet}...'"

        is_grounded = best_score >= self.groundedness_threshold

        return SentenceVerification(
            sentence_idx=0,
            sentence=sentence,
            is_grounded=is_grounded,
            confidence=round(best_score, 4),
            supporting_doc_id=best_doc_id if is_grounded else "None",
            evidence_snippet=best_snippet if is_grounded else "Claim is not corroborated by retrieved context."
        )

    def run(self, generated_text: str, documents: List[Document]) -> Dict[str, Any]:
        start = time.time()
        sentences = self.split_into_sentences(generated_text)
        verifications: List[SentenceVerification] = []

        grounded_count = 0
        filtered_sentences = []

        for idx, sentence in enumerate(sentences):
            v = self.verify_sentence(sentence, documents)
            v.sentence_idx = idx + 1
            verifications.append(v)
            if v.is_grounded:
                grounded_count += 1
                filtered_sentences.append(sentence)
            else:
                filtered_sentences.append(f"[UNVERIFIED CLAIM REMOVED: {sentence[:60]}...]")

        total_sentences = max(len(sentences), 1)
        groundedness_score = round(grounded_count / total_sentences, 4)
        is_hallucinated = groundedness_score < 0.70 or (total_sentences > 1 and grounded_count < total_sentences)

        summary = (
            f"Verified {grounded_count}/{total_sentences} claims grounded in source documents. "
            f"Overall groundedness score: {int(groundedness_score * 100)}%."
        )

        elapsed = (time.time() - start) * 1000.0
        return {
            "is_hallucinated": is_hallucinated,
            "groundedness_score": groundedness_score,
            "sentence_verifications": [v.model_dump() for v in verifications],
            "original_text": generated_text,
            "filtered_text": " ".join(filtered_sentences) if is_hallucinated else generated_text,
            "hallucination_summary": summary,
            "duration_ms": elapsed
        }
