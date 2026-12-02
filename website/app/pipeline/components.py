"""
Document Store and Retriever Components for Haystack 2.x DAG.
"""

from typing import List, Dict, Any, Optional
import time
import numpy as np
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from app.pipeline.dag_engine import Component


class Document(BaseModel):
    id: str
    title: str
    content: str
    meta: Dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0


class InMemoryDocumentStore:
    """Fast, in-memory TF-IDF + Cosine similarity document store."""

    def __init__(self):
        self.documents: Dict[str, Document] = {}
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.doc_vectors: Optional[np.ndarray] = None
        self.doc_ids: List[str] = []

    def write_documents(self, docs: List[Document]):
        for doc in docs:
            self.documents[doc.id] = doc
        self._reindex()

    def add_document(self, title: str, content: str, meta: Optional[Dict[str, Any]] = None) -> Document:
        doc_id = f"doc_{len(self.documents) + 1:03d}"
        doc = Document(id=doc_id, title=title, content=content, meta=meta or {})
        self.documents[doc_id] = doc
        self._reindex()
        return doc

    def _reindex(self):
        if not self.documents:
            self.vectorizer = None
            self.doc_vectors = None
            self.doc_ids = []
            return

        self.doc_ids = list(self.documents.keys())
        corpus = [f"{self.documents[did].title} {self.documents[did].content}" for did in self.doc_ids]
        
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.doc_vectors = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, top_k: int = 3) -> List[Document]:
        if not self.documents or self.vectorizer is None or self.doc_vectors is None:
            return []

        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.doc_vectors).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            doc_id = self.doc_ids[idx]
            original = self.documents[doc_id]
            matched = Document(
                id=original.id,
                title=original.title,
                content=original.content,
                meta=original.meta,
                score=round(score, 4)
            )
            results.append(matched)
        return results

    def get_all(self) -> List[Document]:
        return list(self.documents.values())


class DocumentRetriever(Component):
    """Retrieves top-k documents from the DocumentStore."""
    name = "DocumentRetriever"
    component_type = "retriever"

    def __init__(self, document_store: InMemoryDocumentStore, top_k: int = 3):
        self.document_store = document_store
        self.top_k = top_k

    def run(self, query: str) -> Dict[str, Any]:
        start = time.time()
        docs = self.document_store.search(query, top_k=self.top_k)
        elapsed = (time.time() - start) * 1000.0
        return {
            "documents": docs,
            "query": query,
            "top_score": docs[0].score if docs else 0.0,
            "duration_ms": elapsed
        }


class FallbackWebRetriever(Component):
    """
    Fallback web retriever simulating live web queries
    when internal corpus lacks relevant information.
    """
    name = "FallbackWebRetriever"
    component_type = "web_retriever"

    def __init__(self):
        # Simulated external knowledge base for dynamic web search fallback
        self.external_corpus = [
            Document(
                id="web_001",
                title="Web Search: Quantum Decoherence & Dynamical Decoupling",
                content="Dynamical Decoupling (DD) uses periodic micro-pulse sequences (e.g., CPMG, XY-4) to actively suppress low-frequency environmental magnetic noise, extending qubit T2 coherence time by up to an order of magnitude in superconducting transmon architectures.",
                meta={"source": "external_web_index", "url": "https://arxiv.org/abs/quant-ph/dyn-dec"}
            ),
            Document(
                id="web_002",
                title="Web Search: Artemis II Trajectory & Crew Payload",
                content="NASA's Artemis II mission will send four astronauts on a hybrid lunar free-return trajectory using the Space Launch System (SLS) Block 1 rocket and the Orion spacecraft with European Service Module.",
                meta={"source": "external_web_index", "url": "https://nasa.gov/artemis-ii-flight"}
            ),
            Document(
                id="web_003",
                title="Web Search: Pharmacological Contraindications",
                content="Metformin hydrochloride is primarily eliminated unchanged by renal filtration; concurrent administration with iodinated radiocontrast agents poses a high risk of lactic acidosis.",
                meta={"source": "external_web_index", "url": "https://nih.gov/pubmed/metformin-contra"}
            )
        ]

    def run(self, query: str) -> Dict[str, Any]:
        start = time.time()
        # Simple keyword matching on external corpus
        q_tokens = set(query.lower().split())
        scored = []
        for doc in self.external_corpus:
            d_tokens = set(f"{doc.title} {doc.content}".lower().split())
            overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
            if overlap > 0.15:
                scored.append(Document(
                    id=doc.id,
                    title=doc.title,
                    content=doc.content,
                    meta=doc.meta,
                    score=round(min(overlap * 1.5, 0.92), 4)
                ))
        scored.sort(key=lambda x: x.score, reverse=True)
        elapsed = (time.time() - start) * 1000.0
        return {
            "documents": scored[:2],
            "query": query,
            "source": "web_fallback",
            "duration_ms": elapsed
        }
