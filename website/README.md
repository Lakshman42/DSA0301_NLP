# CorrectRAG: A Self-Reflective Retrieval-Augmented Generation Pipeline

> **Capstone Project:** Advanced NLP & Autonomous AI Systems  
> **Architecture:** Haystack 2.x Directed Acyclic Graph (DAG) with Dynamic Cycles & Reflection  
> **Key Capabilities:** Dynamic Query Rewriting • Tri-State Document Grading • Fine-Grained Hallucination Filtering • Side-by-Side Battle Mode

---

## 📌 Executive Summary & Abstract

Traditional Retrieval-Augmented Generation (Naive RAG) operates as a passive, linear pipeline: it takes a user query, retrieves top-$k$ nearest document vectors, and unconditionally feeds them into a Large Language Model (LLM). This fragile architecture suffers from two critical failure modes:
1. **Retrieval Blindspots & Terminology Mismatch:** When user phrasing diverges from corpus terminology, naive retrievers fetch low-relevance or misleading documents.
2. **Parametric Hallucination:** When supplied with noisy or incomplete context, LLMs hallucinate plausible-sounding falsehoods with high confidence.

**CorrectRAG** solves this by implementing an active, **self-reflective compound AI system** orchestrated via a **Haystack 2.x Directed Acyclic Graph (DAG)** with controlled feedback loops:
* **Tri-State Relevance Evaluator:** Assesses retrieved context into `CORRECT`, `AMBIGUOUS`, or `INCORRECT`.
* **Dynamic Query Rewriter:** When retrieval fails, the system diagnoses missing domain entities and reformulates the query through iterative semantic expansion cycles.
* **Fine-Grained Hallucination Filter:** Audits generated claims proposition-by-proposition against evidence citations, redacting ungrounded claims and guaranteeing verifiable output.

---

## 🏗️ Architectural Topology (Haystack 2.x DAG)

The pipeline is modeled as an executable graph where typed sockets pass context between specialized components:

```mermaid
flowchart TD
    Start([User Query]) --> Retriever[DocumentRetriever: TF-IDF / Cosine Vector Search]
    Retriever --> Evaluator{DocumentRelevanceEvaluator: Tri-State Grader}
    
    Evaluator -->|INCORRECT: Low Relevance| Rewriter[DynamicQueryRewriter: Entity Expansion Loop]
    Rewriter -->|Loop Iteration < Max Budget| Retriever
    
    Evaluator -->|Exceeded Rewrite Budget| WebFallback[FallbackWebRetriever: External Search Engine]
    WebFallback --> Generator
    
    Evaluator -->|AMBIGUOUS: Partial Relevance| FilterDocs[Context Stripper & Rewriter]
    FilterDocs --> Generator
    
    Evaluator -->|CORRECT: High Confidence| Generator[ContextAugmentedGenerator: Grounded Synthesis]
    Generator --> HallucinationFilter{Hallucination & Faithfulness Filter}
    
    HallucinationFilter -->|Unverified Claims Detected| AuditLog[Redact / Flag Hallucinations]
    AuditLog --> FinalAnswer([Verified Grounded Output])
    
    HallucinationFilter -->|100% Grounded in Evidence| FinalAnswer
```

---

## 🔬 Core Engineering Innovations

### 1. Tri-State Document Relevance Evaluator
Unlike binary classifiers, CorrectRAG implements a continuous confidence-scoring mechanism blending vector similarity and lexical density:
$$\text{Score}(q, d) = \alpha \cdot \text{Sim}_{\cos}(q, d) + (1 - \alpha) \cdot \text{Overlap}(q, d)$$
* **$\text{Score} \ge \theta_{\text{high}}$ (0.55):** Classified as `CORRECT`. Proceeds directly to generation.
* **$\theta_{\text{low}} \le \text{Score} < \theta_{\text{high}}$ (0.28 to 0.55):** Classified as `AMBIGUOUS`. Irrelevant chunks are discarded; queries are rewritten to retrieve supporting context.
* **$\text{Score} < \theta_{\text{low}}$ (0.28):** Classified as `INCORRECT`. Triggers the Dynamic Query Rewriter loop.

### 2. Multi-Stage Dynamic Query Rewriting
When an evaluator rejects context, the rewriter deploys tiered strategies across cycles:
* **Cycle 1 (Entity Disambiguation):** Strips conversational stop-phrases (*"tell me how"*, *"can you explain"*) and enriches domain-specific vocabulary.
* **Cycle 2 (Sub-Query Decomposition):** Reformulates the query around canonical technical nomenclature.
* **Cycle 3 (External Web Fallback):** If internal knowledge remains insufficient, the DAG branches to the external search engine fallback.

### 3. Sentence-Level Groundedness & Faithfulness Audit
Post-generation, the response is parsed into individual factual propositions $S = \{s_1, s_2, \dots, s_n\}$ and checked against retrieved documents:
$$\text{Groundedness} = \frac{\sum_{i=1}^{n} \mathbb{I}(\text{Faithful}(s_i, D_{\text{context}}))}{n}$$
If uncorroborated assertions are detected, the system highlights the ungrounded text and issues an audit alert.

---

## 💻 Web Dashboard & Interactive Demo

The included web application provides an intuitive research demonstration interface:

1. **Live DAG Flowchart Playground:**
   * Watch nodes illuminate in real time as the pipeline routes between components.
   * Visual gauge displaying the real-time **Faithfulness / Groundedness Metric** ($0\%$ to $100\%$).
   * Full step-by-step **Query Self-Correction Journey** log showing query evolution.
   * Sentence-by-sentence verification audit citing exact document IDs.
2. **Battle Mode (Naive RAG vs. CorrectRAG):**
   * Side-by-side comparison on challenging queries.
   * Quantifies hallucinations generated by naive RAG vs. $100\%$ grounded responses delivered by CorrectRAG.
3. **Interactive Knowledge Base Manager:**
   * Browse pre-loaded domains (Quantum Computing, Aerospace, Pharmacology, Cybersecurity).
   * Ingest custom passages directly from the UI with real-time vector re-indexing.
4. **Architecture & Capstone Specification Tab:**
   * Built-in academic breakdown, formulas, and Haystack 2.x code snippets.

---

## 🚀 Quickstart Guide

### 1. Requirements
* Python 3.10+
* Dependencies in `requirements.txt` (`fastapi`, `uvicorn`, `scikit-learn`, `numpy`, `pydantic`).

### 2. Launch the Application
Run the launcher script from the `NLP` directory:
```bash
python NLP/run.py
```
Or with `uvicorn`:
```bash
cd NLP
uvicorn app.main:app --reload --port 8000
```

### 3. Access the Web Dashboard
* **Web UI:** Open your browser to [http://127.0.0.1:8000](http://127.0.0.1:8000)
* **Interactive OpenAPI Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🧪 Testing & Verification

Run the comprehensive unit test suite:
```bash
python -u NLP/tests/test_pipeline.py
```

All 6 integration tests cover:
* Document Store vector indexing & cosine search
* Tri-State document grading thresholds
* Dynamic query rewriting & conversational prefix stripping
* Hallucination detection & unverified claim filtering
* End-to-end DAG execution tracing
* Side-by-side Battle Mode comparison

---

## 📁 Repository Structure

```text
NLP/
├── app/
│   ├── main.py                     # FastAPI server, REST routes, static file mounting
│   ├── pipeline/
│   │   ├── dag_engine.py           # Haystack 2.x DAG pipeline engine & trace logger
│   │   ├── components.py           # DocumentStore, DocumentRetriever, WebFallback
│   │   ├── evaluators.py           # Tri-State Document Relevance Evaluator
│   │   ├── rewriter.py             # Dynamic Query Rewriter & entity expansion
│   │   ├── generator.py            # Context-augmented synthesis engine
│   │   ├── hallucination_filter.py # Proposition-level groundedness auditor
│   │   └── correct_rag.py          # Full DAG orchestrator & Naive RAG baseline
│   ├── data/
│   │   ├── knowledge_base.json     # Preloaded domain documents
│   │   └── sample_queries.json     # Benchmark queries demonstrating edge cases
│   └── static/
│       ├── index.html              # Sleek dark-mode dashboard UI
│       ├── app.js                  # Frontend state machine & live DAG visualizer
│       └── style.css               # Glassmorphic styling, glowing nodes, animations
├── tests/
│   └── test_pipeline.py            # Unit & integration test suite
├── requirements.txt                # Python dependencies
├── run.py                          # One-click server launcher
└── README.md                       # Comprehensive Capstone documentation
```
