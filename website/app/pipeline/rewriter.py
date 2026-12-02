"""
Dynamic Query Rewriter Component for CorrectRAG.
Implements iterative reflection and query transformation when retrieval fails or is ambiguous.
"""

from typing import Dict, Any, List
import time
import re
from app.pipeline.dag_engine import Component


class DynamicQueryRewriter(Component):
    """
    Transforms low-performing or ambiguous queries into higher-precision queries.
    Uses multi-stage heuristics and semantic expansion patterns.
    """
    name = "DynamicQueryRewriter"
    component_type = "rewriter"

    def __init__(self):
        # Domain expansion dictionary for common technical/scientific capstone terms
        self.domain_expansions = {
            "qubit": ["quantum bit", "superconducting transmon", "decoherence", "T1 T2 relaxation time"],
            "decoherence": ["dynamical decoupling", "noise suppression", "qubit coherence time", "CPMG sequence"],
            "metformin": ["metformin hydrochloride", "contraindications", "renal clearance", "lactic acidosis"],
            "artemis": ["Artemis II", "NASA lunar free-return trajectory", "Orion spacecraft", "SLS rocket"],
            "ddos": ["distributed denial of service", "SYN flood", "rate limiting", "traffic mitigation", "WAF"],
            "cve": ["common vulnerabilities and exposures", "CVSS risk score", "exploit vector", "zero-day"]
        }

    def clean_query(self, query: str) -> str:
        # Strip conversational prefix phrases
        prefixes = [
            r"^(can you\s+)?tell me (about|how|what)\s+",
            r"^what (is|are)\s+",
            r"^explain\s+(how\s+)?",
            r"^give me details on\s+",
            r"^how does\s+",
            r"^please describe\s+"
        ]
        cleaned = query.strip()
        for p in prefixes:
            cleaned = re.sub(p, "", cleaned, flags=re.IGNORECASE).strip()
        return cleaned

    def rewrite(self, query: str, iteration: int = 1, evaluated_rationale: str = "") -> Dict[str, Any]:
        start = time.time()
        core_query = self.clean_query(query)
        words = [w.lower() for w in re.findall(r"\b\w+\b", core_query)]

        expansions = []
        for w in words:
            if w in self.domain_expansions:
                expansions.extend(self.domain_expansions[w])

        strategy = ""
        rewritten = ""

        if iteration == 1:
            # Stage 1: Entity Disambiguation & Targeted Keyword Enrichment
            if expansions:
                # Add top 2 related domain concepts
                unique_exp = [e for e in expansions if e not in core_query.lower()][:2]
                rewritten = f"{core_query} {' '.join(unique_exp)}"
                strategy = f"Entity Enrichment: Appended domain-specific terminology ({', '.join(unique_exp)})."
            else:
                rewritten = f"{core_query} mechanism architecture overview"
                strategy = "Keyword Expansion: Added high-relevance intent anchors."

        elif iteration == 2:
            # Stage 2: Decomposition & Fallback-ready query
            if expansions:
                rewritten = f"{' '.join(expansions[:3])} {core_query}"
                strategy = "Deep Decomposition: Reformulated query prioritizing canonical terminology."
            else:
                rewritten = f"{core_query} key features analysis"
                strategy = "Broad Semantic Sweep: Reformulating for broader semantic recall."

        else:
            # Stage 3: Minimalist core entity extraction
            rewritten = " ".join([w for w in words if len(w) > 3])
            strategy = "Minimalist Entity Extraction: Stripped non-essential tokens."

        elapsed = (time.time() - start) * 1000.0
        return {
            "original_query": query,
            "rewritten_query": rewritten.strip(),
            "iteration": iteration,
            "strategy": strategy,
            "reflection_note": f"Evaluator noted: '{evaluated_rationale}'. Applying {strategy}",
            "duration_ms": elapsed
        }

    def run(self, query: str, iteration: int = 1, rationale: str = "") -> Dict[str, Any]:
        return self.rewrite(query=query, iteration=iteration, evaluated_rationale=rationale)
