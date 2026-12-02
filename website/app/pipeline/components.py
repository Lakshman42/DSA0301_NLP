"""
Document Store and Retriever Components for Haystack 2.x DAG.
"""

from typing import List, Dict, Any, Optional
from collections import Counter
import math
import re
import time
from pydantic import BaseModel, Field
from app.pipeline.dag_engine import Component


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "this", "these", "those", "or", "via", "such",
}


def _tokenize_ngrams(text: str) -> List[str]:
    words = [w for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in _STOP_WORDS]
    bigrams = [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


class Document(BaseModel):
    id: str
    title: str
    content: str
    meta: Dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0


class InMemoryDocumentStore:
    """Fast, pure-Python TF-IDF + Cosine similarity document store."""

    def __init__(self):
        self.documents: Dict[str, Document] = {}
        self.idf: Dict[str, float] = {}
        self.doc_vectors: List[Dict[str, float]] = []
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

    def _vectorize(self, tokens: List[str]) -> Dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vec: Dict[str, float] = {}
        norm_sq = 0.0
        for term, tf in counts.items():
            idf_val = self.idf.get(term)
            if idf_val is None:
                continue
            w = (1.0 + math.log(tf)) * idf_val
            vec[term] = w
            norm_sq += w * w
        norm = math.sqrt(norm_sq)
        if norm > 0:
            for term in vec:
                vec[term] /= norm
        return vec

    def _reindex(self):
        if not self.documents:
            self.idf = {}
            self.doc_vectors = []
            self.doc_ids = []
            return

        self.doc_ids = list(self.documents.keys())
        tokenized_docs = [
            _tokenize_ngrams(f"{self.documents[did].title} {self.documents[did].content}")
            for did in self.doc_ids
        ]
        n_docs = len(tokenized_docs)
        df: Counter = Counter()
        for toks in tokenized_docs:
            df.update(set(toks))

        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for term, freq in df.items()
        }
        self.doc_vectors = [self._vectorize(toks) for toks in tokenized_docs]

    def search(self, query: str, top_k: int = 3) -> List[Document]:
        if not self.documents or not self.doc_vectors:
            return []

        q_vec = self._vectorize(_tokenize_ngrams(query))
        scored: List[tuple] = []
        for idx, d_vec in enumerate(self.doc_vectors):
            sim = sum(val * d_vec.get(term, 0.0) for term, val in q_vec.items())
            scored.append((sim, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        results = []
        for sim, idx in scored[:top_k]:
            doc_id = self.doc_ids[idx]
            original = self.documents[doc_id]
            matched = Document(
                id=original.id,
                title=original.title,
                content=original.content,
                meta=original.meta,
                score=round(float(sim), 4)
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
