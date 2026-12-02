"""
CorrectRAG Pipeline Orchestrator.
Composes Haystack 2.x DAG components with conditional loops, reflection, and verification.
Also provides Naive RAG baseline and Battle Mode engine.
"""

from typing import Dict, Any, List, Optional
import time
from app.pipeline.dag_engine import Pipeline, DAGNodeExecution
from app.pipeline.components import InMemoryDocumentStore, DocumentRetriever, FallbackWebRetriever, Document
from app.pipeline.evaluators import DocumentRelevanceEvaluator
from app.pipeline.rewriter import DynamicQueryRewriter
from app.pipeline.generator import ContextAugmentedGenerator
from app.pipeline.hallucination_filter import HallucinationAndFaithfulnessFilter


class CorrectRAGSystem:
    """
    Main system managing both CorrectRAG (Self-Reflective DAG) and Naive RAG pipelines.
    """

    def __init__(self, document_store: InMemoryDocumentStore, provider: str = "mock", api_key: Optional[str] = None):
        self.doc_store = document_store
        self.provider = provider
        self.api_key = api_key

        # Initialize Components
        self.retriever = DocumentRetriever(self.doc_store, top_k=3)
        self.evaluator = DocumentRelevanceEvaluator(high_threshold=0.55, low_threshold=0.28)
        self.rewriter = DynamicQueryRewriter()
        self.web_retriever = FallbackWebRetriever()
        self.generator = ContextAugmentedGenerator(provider=provider, api_key=api_key)
        self.hallucination_filter = HallucinationAndFaithfulnessFilter(groundedness_threshold=0.60)

        # Build DAG Pipeline definition
        self.pipeline = Pipeline(name="CorrectRAG_DAG", max_loops=2)
        self._build_pipeline_graph()

    def _build_pipeline_graph(self):
        self.pipeline.add_component("retriever", self.retriever)
        self.pipeline.add_component("evaluator", self.evaluator)
        self.pipeline.add_component("rewriter", self.rewriter)
        self.pipeline.add_component("web_retriever", self.web_retriever)
        self.pipeline.add_component("generator", self.generator)
        self.pipeline.add_component("hallucination_filter", self.hallucination_filter)

        # Connect sockets
        self.pipeline.connect("retriever", "evaluator", "documents", "documents")
        self.pipeline.connect("evaluator", "rewriter", "requires_rewrite", "trigger")
        self.pipeline.connect("rewriter", "retriever", "rewritten_query", "query")
        self.pipeline.connect("evaluator", "web_retriever", "requires_fallback", "trigger")
        self.pipeline.connect("evaluator", "generator", "evaluated_docs", "documents")
        self.pipeline.connect("generator", "hallucination_filter", "generated_text", "generated_text")

    def run_correct_rag(self, query: str, max_rewrites: int = 2) -> Dict[str, Any]:
        """Executes the complete Self-Reflective CorrectRAG DAG loop."""
        self.pipeline.reset_trace()
        start_total = time.time()

        current_query = query
        rewrites_history: List[Dict[str, Any]] = []
        final_docs: List[Document] = []
        loop_count = 0
        used_web_fallback = False

        # Phase 1: Retrieval & Relevance Evaluation with Cyclic DAG Loop
        while loop_count <= max_rewrites:
            # Step A: Document Retrieval
            retrieval_res = self.retriever.run(query=current_query)
            retrieved_docs: List[Document] = retrieval_res["documents"]

            self.pipeline.log_step(
                node_id="retriever",
                action_type="vector_retrieval",
                status="success",
                duration_ms=retrieval_res["duration_ms"],
                inputs={"query": current_query, "iteration": loop_count + 1},
                outputs={"docs_found": len(retrieved_docs), "top_score": retrieval_res["top_score"]},
                notes=f"Retrieved {len(retrieved_docs)} candidate documents."
            )

            # Step B: Tri-State Relevance Evaluation
            eval_res = self.evaluator.run(query=current_query, documents=retrieved_docs)
            grade = eval_res["overall_grade"]

            self.pipeline.log_step(
                node_id="evaluator",
                action_type="tri_state_evaluation",
                status="success" if grade == "CORRECT" else ("warning" if grade == "AMBIGUOUS" else "rewriting"),
                duration_ms=eval_res["duration_ms"],
                inputs={"query": current_query, "doc_count": len(retrieved_docs)},
                outputs={"grade": grade, "mean_confidence": eval_res["mean_confidence"]},
                notes=f"Relevance grade: {grade}. Rationale: {eval_res['summary_rationale']}"
            )

            if grade == "CORRECT":
                final_docs = retrieved_docs
                break

            elif grade == "AMBIGUOUS":
                # Filter out low-grade documents
                filtered = [
                    d["document"] for d in eval_res["evaluated_docs"]
                    if d["grade"] in ["CORRECT", "AMBIGUOUS"]
                ]
                final_docs = [Document(**d) for d in filtered]
                if loop_count >= max_rewrites:
                    break

            # Need query rewriting or fallback
            loop_count += 1
            if loop_count > max_rewrites:
                # Trigger Web Search Fallback
                web_res = self.web_retriever.run(query=current_query)
                used_web_fallback = True
                final_docs.extend(web_res["documents"])

                self.pipeline.log_step(
                    node_id="web_retriever",
                    action_type="web_search_fallback",
                    status="success",
                    duration_ms=web_res["duration_ms"],
                    inputs={"query": current_query},
                    outputs={"web_docs_found": len(web_res["documents"])},
                    notes="Exceeded rewrite budget. Triggered external web fallback."
                )
                break

            # Execute Dynamic Query Rewriting
            rewrite_res = self.rewriter.run(
                query=current_query,
                iteration=loop_count,
                rationale=eval_res["summary_rationale"]
            )
            rewrites_history.append(rewrite_res)
            current_query = rewrite_res["rewritten_query"]

            self.pipeline.log_step(
                node_id="rewriter",
                action_type="dynamic_query_rewriting",
                status="rewriting",
                duration_ms=rewrite_res["duration_ms"],
                inputs={"previous_query": rewrite_res["original_query"], "iteration": loop_count},
                outputs={"rewritten_query": current_query, "strategy": rewrite_res["strategy"]},
                notes=rewrite_res["reflection_note"]
            )

        # Phase 2: Generation from Verified Context
        gen_res = self.generator.run(query=query, documents=final_docs, is_naive_mode=False)
        candidate_text = gen_res["generated_text"]

        self.pipeline.log_step(
            node_id="generator",
            action_type="grounded_synthesis",
            status="success",
            duration_ms=gen_res["duration_ms"],
            inputs={"context_doc_count": len(final_docs)},
            outputs={"text_length": len(candidate_text)},
            notes="Synthesized answer strictly from verified document context."
        )

        # Phase 3: Hallucination & Faithfulness Verification Filter
        filter_res = self.hallucination_filter.run(generated_text=candidate_text, documents=final_docs)
        is_hallucinated = filter_res["is_hallucinated"]
        groundedness_score = filter_res["groundedness_score"]
        final_answer = filter_res["filtered_text"]

        self.pipeline.log_step(
            node_id="hallucination_filter",
            action_type="faithfulness_audit",
            status="filtered" if is_hallucinated else "success",
            duration_ms=filter_res["duration_ms"],
            inputs={"claim_count": len(filter_res["sentence_verifications"])},
            outputs={"is_hallucinated": is_hallucinated, "groundedness_score": groundedness_score},
            notes=filter_res["hallucination_summary"]
        )

        total_elapsed = (time.time() - start_total) * 1000.0

        return {
            "mode": "CorrectRAG",
            "answer": final_answer,
            "original_query": query,
            "final_query": current_query,
            "rewrites_count": len(rewrites_history),
            "rewrites_history": rewrites_history,
            "used_web_fallback": used_web_fallback,
            "retrieved_documents": [d.model_dump() for d in final_docs],
            "evaluation": eval_res,
            "hallucination_result": filter_res,
            "is_hallucinated": is_hallucinated,
            "groundedness_score": groundedness_score,
            "execution_trace": [step.model_dump() for step in self.pipeline.execution_trace],
            "total_duration_ms": round(total_elapsed, 2)
        }

    def run_naive_rag(self, query: str) -> Dict[str, Any]:
        """Executes a standard single-pass naive RAG pipeline without self-reflection."""
        start_total = time.time()
        
        # 1. Single retrieval pass
        retrieval_res = self.retriever.run(query=query)
        docs = retrieval_res["documents"]

        # 2. Direct generation without grading or query rewriting
        gen_res = self.generator.run(query=query, documents=docs, is_naive_mode=True)
        raw_text = gen_res["generated_text"]

        # 3. Post-facto evaluation to measure hallucination rate
        filter_res = self.hallucination_filter.run(generated_text=raw_text, documents=docs)

        total_elapsed = (time.time() - start_total) * 1000.0

        trace = [
            DAGNodeExecution(
                step=1,
                node_id="retriever",
                component_name="NaiveRetriever",
                action_type="vector_retrieval",
                status="success",
                inputs={"query": query},
                outputs={"docs_found": len(docs)},
                duration_ms=round(retrieval_res["duration_ms"], 2),
                notes="Single pass retrieval without quality grading."
            ).model_dump(),
            DAGNodeExecution(
                step=2,
                node_id="generator",
                component_name="NaiveGenerator",
                action_type="unconstrained_synthesis",
                status="warning" if filter_res["is_hallucinated"] else "success",
                inputs={"doc_count": len(docs)},
                outputs={"text_length": len(raw_text)},
                duration_ms=round(gen_res["duration_ms"], 2),
                notes="Generated response directly without faithfulness filtering."
            ).model_dump()
        ]

        return {
            "mode": "NaiveRAG",
            "answer": raw_text,
            "original_query": query,
            "rewrites_count": 0,
            "rewrites_history": [],
            "used_web_fallback": False,
            "retrieved_documents": [d.model_dump() for d in docs],
            "evaluation": {"overall_grade": "SKIPPED", "mean_confidence": docs[0].score if docs else 0.0},
            "hallucination_result": filter_res,
            "is_hallucinated": filter_res["is_hallucinated"],
            "groundedness_score": filter_res["groundedness_score"],
            "execution_trace": trace,
            "total_duration_ms": round(total_elapsed, 2)
        }

    def run_battle(self, query: str) -> Dict[str, Any]:
        """Runs Naive RAG vs CorrectRAG side-by-side to highlight differences."""
        naive_result = self.run_naive_rag(query)
        correct_result = self.run_correct_rag(query)

        metrics_comparison = {
            "groundedness_improvement": round(
                (correct_result["groundedness_score"] - naive_result["groundedness_score"]) * 100, 1
            ),
            "naive_hallucinated": naive_result["is_hallucinated"],
            "correct_hallucinated": correct_result["is_hallucinated"],
            "naive_groundedness": f"{int(naive_result['groundedness_score'] * 100)}%",
            "correct_groundedness": f"{int(correct_result['groundedness_score'] * 100)}%",
            "rewrites_performed": correct_result["rewrites_count"],
            "web_fallback_triggered": correct_result["used_web_fallback"],
            "latency_diff_ms": round(correct_result["total_duration_ms"] - naive_result["total_duration_ms"], 2)
        }

        return {
            "query": query,
            "naive_rag": naive_result,
            "correct_rag": correct_result,
            "comparison": metrics_comparison
        }
