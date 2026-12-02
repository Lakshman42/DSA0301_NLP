"""
Unit and Integration Tests for CorrectRAG Pipeline Components.
"""

import unittest
import sys
from pathlib import Path

# Add NLP root to python path
NLP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(NLP_DIR))

from app.pipeline.components import InMemoryDocumentStore, Document, DocumentRetriever
from app.pipeline.evaluators import DocumentRelevanceEvaluator
from app.pipeline.rewriter import DynamicQueryRewriter
from app.pipeline.hallucination_filter import HallucinationAndFaithfulnessFilter
from app.pipeline.correct_rag import CorrectRAGSystem


class TestCorrectRAGComponents(unittest.TestCase):

    def setUp(self):
        self.doc_store = InMemoryDocumentStore()
        self.docs = [
            Document(
                id="doc_001",
                title="Quantum Decoherence and Transmon Qubits",
                content="Superconducting transmon qubits suffer from dephasing caused by low-frequency flux noise.",
                meta={"category": "Quantum"}
            ),
            Document(
                id="doc_002",
                title="Dynamical Decoupling Pulse Sequences",
                content="Dynamical decoupling sequences such as CPMG actively mitigate low-frequency dephasing, extending coherence.",
                meta={"category": "Quantum"}
            ),
            Document(
                id="doc_003",
                title="Metformin Contraindications",
                content="Metformin should be avoided in severe renal dysfunction due to lactic acidosis.",
                meta={"category": "Medical"}
            )
        ]
        self.doc_store.write_documents(self.docs)

    def test_document_retrieval(self):
        retriever = DocumentRetriever(self.doc_store, top_k=2)
        res = retriever.run("qubit transmon flux noise")
        self.assertEqual(len(res["documents"]), 2)
        self.assertEqual(res["documents"][0].id, "doc_001")
        self.assertGreater(res["top_score"], 0.2)

    def test_evaluator_tri_state(self):
        evaluator = DocumentRelevanceEvaluator(high_threshold=0.50, low_threshold=0.25)
        # Test Correct
        correct_res = evaluator.run("transmon qubit flux noise", [self.docs[0]])
        self.assertIn(correct_res["overall_grade"], ["CORRECT", "AMBIGUOUS"])

        # Test Incorrect
        incorrect_res = evaluator.run("ancient roman architecture aqueducts", [self.docs[0]])
        self.assertEqual(incorrect_res["overall_grade"], "INCORRECT")
        self.assertTrue(incorrect_res["requires_rewrite"])

    def test_dynamic_query_rewriter(self):
        rewriter = DynamicQueryRewriter()
        res = rewriter.run(query="tell me how qubit coherence works", iteration=1)
        self.assertIn("rewritten_query", res)
        # Verify conversational prefixes were removed and domain terms expanded
        self.assertNotIn("tell me how", res["rewritten_query"].lower())
        self.assertGreaterEqual(res["iteration"], 1)

    def test_hallucination_filter(self):
        filter_comp = HallucinationAndFaithfulnessFilter(groundedness_threshold=0.50)
        # Grounded text
        grounded_text = "Superconducting transmon qubits suffer from dephasing caused by flux noise."
        grounded_res = filter_comp.run(grounded_text, [self.docs[0]])
        self.assertFalse(grounded_res["is_hallucinated"])
        self.assertGreaterEqual(grounded_res["groundedness_score"], 0.70)

        # Hallucinated text
        hallucinated_text = (
            "The transmon qubit was invented in 1942 by Albert Einstein during the Apollo mission. "
            "It generates green laser beams across 500 gigahertz bandwidth."
        )
        fake_res = filter_comp.run(hallucinated_text, [self.docs[0]])
        self.assertTrue(fake_res["is_hallucinated"])
        self.assertLess(fake_res["groundedness_score"], 0.50)

    def test_end_to_end_correct_rag_system(self):
        sys = CorrectRAGSystem(self.doc_store, provider="mock")
        res = sys.run_correct_rag("explain qubit pulse sequences")
        self.assertEqual(res["mode"], "CorrectRAG")
        self.assertIn("answer", res)
        self.assertGreater(len(res["execution_trace"]), 0)

    def test_battle_mode(self):
        sys = CorrectRAGSystem(self.doc_store, provider="mock")
        battle = sys.run_battle("explain qubit pulse sequences")
        self.assertIn("naive_rag", battle)
        self.assertIn("correct_rag", battle)
        self.assertIn("comparison", battle)


if __name__ == "__main__":
    unittest.main()
