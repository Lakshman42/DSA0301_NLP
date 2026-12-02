"""
Tri-State Document Relevance Evaluator Component for CorrectRAG.
Implements the CRAG (Corrective Retrieval-Augmented Generation) evaluator architecture
with Decompose-Then-Recompose fine-grained snippet filtering (Yan et al., 2024).
"""

from typing import List, Dict, Any, Tuple
import time
import re
from pydantic import BaseModel, Field
from app.pipeline.dag_engine import Component
from app.pipeline.components import Document


class DecomposedSnippet(BaseModel):
    sentence: str
    relevance: float
    is_retained: bool


class EvaluatedDocument(BaseModel):
    document: Document
    relevance_score: float
    grade: str  # "CORRECT", "AMBIGUOUS", "INCORRECT"
    rationale: str
    decomposed_snippets: List[DecomposedSnippet] = Field(default_factory=list)
    recomposed_content: str = ""


class EvaluationResult(BaseModel):
    overall_grade: str  # "CORRECT", "AMBIGUOUS", "INCORRECT"
    mean_confidence: float
    context_relevance_score: float
    evaluated_docs: List[EvaluatedDocument]
    requires_rewrite: bool
    requires_filtering: bool
    summary_rationale: str


class DocumentRelevanceEvaluator(Component):
    """
    Evaluates retrieved documents against the user query.
    Categorizes context into Tri-State: CORRECT, AMBIGUOUS, or INCORRECT.
    Executes Decompose-Then-Recompose fact refinement to strip non-essential noise.
    """
    name = "DocumentRelevanceEvaluator"
    component_type = "evaluator"

    def __init__(self, high_threshold: float = 0.55, low_threshold: float = 0.28):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold

    def decompose_then_recompose(self, query: str, doc_content: str) -> Tuple[List[DecomposedSnippet], str]:
        """
        CRAG Decompose-Then-Recompose algorithm:
        1. Decomposes raw document text into atomic sentences.
        2. Scores each sentence for query relevance.
        3. Recomposes only the high-value factual sentences, stripping irrelevant filler.
        """
        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", doc_content)
        sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 8]
        if not sentences:
            sentences = [doc_content.strip()]

        q_words = set(re.findall(r"\b\w{3,}\b", query.lower()))
        snippets: List[DecomposedSnippet] = []
        retained_sentences = []

        for s in sentences:
            s_words = set(re.findall(r"\b\w{3,}\b", s.lower()))
            overlap = len(q_words & s_words) / max(len(q_words), 1) if q_words else 0.0
            relevance = round(overlap, 4)
            # Retain if relevant or if it's the core lead sentence
            is_retained = relevance >= 0.15 or len(snippets) == 0

            snippets.append(DecomposedSnippet(
                sentence=s,
                relevance=relevance,
                is_retained=is_retained
            ))
            if is_retained:
                retained_sentences.append(s)

        recomposed = " ".join(retained_sentences) if retained_sentences else doc_content
        return snippets, recomposed

    def grade_single_doc(self, query: str, doc: Document) -> Tuple[str, float, str, List[DecomposedSnippet], str]:
        q_words = set(w.lower() for w in query.split() if len(w) > 2)
        doc_words = set(w.lower() for w in f"{doc.title} {doc.content}".split() if len(w) > 2)

        if not q_words:
            return "INCORRECT", 0.0, "Empty or stop-word only query.", [], doc.content

        overlap = len(q_words & doc_words) / len(q_words)
        
        # Combined confidence metric blending vector similarity and keyword overlap
        if doc.score > 0.0:
            blended_score = round(0.55 * doc.score + 0.45 * overlap, 4)
        else:
            blended_score = round(overlap, 4)

        # Apply Decompose-Then-Recompose
        snippets, recomposed = self.decompose_then_recompose(query, doc.content)

        if blended_score >= self.high_threshold:
            grade = "CORRECT"
            rationale = f"High contextual match (confidence: {blended_score}). Verified key domain entities."
        elif blended_score >= self.low_threshold:
            grade = "AMBIGUOUS"
            rationale = f"Partial semantic match (confidence: {blended_score}). Covers secondary aspects; refined via decompose-then-recompose."
        else:
            grade = "INCORRECT"
            rationale = f"Insufficient relevance (confidence: {blended_score}). Lacks vital query entities or context."

        return grade, blended_score, rationale, snippets, recomposed

    def run(self, query: str, documents: List[Document]) -> Dict[str, Any]:
        start = time.time()
        if not documents:
            elapsed = (time.time() - start) * 1000.0
            return {
                "overall_grade": "INCORRECT",
                "mean_confidence": 0.0,
                "context_relevance_score": 0.0,
                "evaluated_docs": [],
                "requires_rewrite": True,
                "requires_filtering": False,
                "summary_rationale": "No documents retrieved for query.",
                "duration_ms": elapsed
            }

        evaluated = []
        scores = []
        correct_count = 0

        for doc in documents:
            grade, score, rationale, snippets, recomposed = self.grade_single_doc(query, doc)
            if grade in ["CORRECT", "AMBIGUOUS"]:
                correct_count += 1

            evaluated.append(EvaluatedDocument(
                document=doc,
                relevance_score=score,
                grade=grade,
                rationale=rationale,
                decomposed_snippets=snippets,
                recomposed_content=recomposed
            ))
            scores.append(score)

        mean_score = round(sum(scores) / len(scores), 4)
        context_relevance = round(correct_count / max(len(documents), 1), 4)
        top_grade = evaluated[0].grade

        # Tri-State Decision Logic
        if top_grade == "CORRECT" or mean_score >= self.high_threshold:
            overall = "CORRECT"
            req_rewrite = False
            req_filtering = any(d.grade == "INCORRECT" for d in evaluated)
            summary = f"Documents are sufficiently relevant (mean score: {mean_score}). Ready for generation."
        elif top_grade == "AMBIGUOUS" or mean_score >= self.low_threshold:
            overall = "AMBIGUOUS"
            req_rewrite = True
            req_filtering = True
            summary = f"Documents partially relevant (mean score: {mean_score}). Recommended query rewriting and context striping."
        else:
            overall = "INCORRECT"
            req_rewrite = True
            req_filtering = True
            summary = f"Documents failed relevance thresholds (mean score: {mean_score}). Dynamic query rewriting required."

        elapsed = (time.time() - start) * 1000.0
        return {
            "overall_grade": overall,
            "mean_confidence": mean_score,
            "context_relevance_score": context_relevance,
            "evaluated_docs": [d.model_dump() for d in evaluated],
            "requires_rewrite": req_rewrite,
            "requires_filtering": req_filtering,
            "summary_rationale": summary,
            "duration_ms": elapsed
        }
