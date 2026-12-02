"""
FastAPI Server for CorrectRAG & AI Study Companion System.
Provides REST APIs for:
1. Dynamic Document Upload & Parsing (PDF, DOCX, TXT)
2. Interactive Quiz & Exam Generation with Grounded Grading
3. Knowledge Gap Diagnosis & Revision Pointers
4. Flashcard & Study Guide Generation
5. CorrectRAG Self-Reflective Retrieval & Battle Mode
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure project root is on sys.path for both local and Vercel zero-config runtime
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.pipeline.components import InMemoryDocumentStore, Document
from app.pipeline.correct_rag import CorrectRAGSystem
from app.pipeline.document_parser import DocumentParser
from app.pipeline.study_engine import StudyEngine, QuizQuestion, QuizSubmission

# Initialize paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="EduSwara: AI Multi-Format Study Companion & Live Exam System",
    description="Upload any study material (PDF, DOCX, PPTX, Excel, CSV, TXT), take grounded tests, and study with verified RAG.",
    version="2.5.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global in-memory Document Store and Engines
doc_store = InMemoryDocumentStore()
parser = DocumentParser(chunk_size_words=140, overlap_words=25)


def load_initial_knowledge_base():
    kb_path = DATA_DIR / "knowledge_base.json"
    if kb_path.exists():
        with open(kb_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            docs = [
                Document(
                    id=item["id"],
                    title=item["title"],
                    content=item["content"],
                    meta=item.get("meta", {})
                )
                for item in data
            ]
            doc_store.write_documents(docs)


load_initial_knowledge_base()

# Load gitignored .env if present (never hardcode secrets in tracked source)
_env_path = BASE_DIR.parent / ".env"
if _env_path.exists():
    with open(_env_path, "r", encoding="utf-8") as _ef:
        for _line in _ef:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

# Auto-detect LLM provider from environment if available
_initial_provider = (os.getenv("LLM_PROVIDER") or "").lower().strip()
if not _initial_provider:
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        _initial_provider = "gemini"
    elif os.getenv("OPENAI_API_KEY"):
        _initial_provider = "openai"
    elif os.getenv("LLAMA_API_KEY") or (os.getenv("LLM_API_KEY") or "").startswith("LLM_"):
        _initial_provider = "llama"
    elif os.getenv("LLM_API_KEY"):
        _initial_provider = "openai"
    else:
        _initial_provider = "mock"

# Initialize Pipelines
system = CorrectRAGSystem(document_store=doc_store, provider=_initial_provider)
if os.getenv("LLM_MODEL") or os.getenv("LLM_BASE_URL"):
    system.generator.configure(
        provider=_initial_provider,
        api_key=os.getenv("LLM_API_KEY"),
        model_name=os.getenv("LLM_MODEL"),
        base_url=os.getenv("LLM_BASE_URL"),
    )
study_engine = StudyEngine(doc_store=doc_store, generator=system.generator)

# In-memory storage for active test session
active_quiz_cache: Dict[str, List[QuizQuestion]] = {}


# --- Pydantic Request Models ---
class QueryRequest(BaseModel):
    query: str
    mode: str = Field(default="correct", description="'correct' or 'naive'")
    max_rewrites: int = Field(default=2, ge=1, le=5)


class BattleRequest(BaseModel):
    query: str


class AddDocumentRequest(BaseModel):
    title: str
    content: str
    category: Optional[str] = "General"
    author: Optional[str] = "User Added"


class GenerateQuizRequest(BaseModel):
    subject: Optional[str] = None
    difficulty: str = Field(default="medium", pattern="^(easy|medium|hard)$")
    question_type: str = Field(default="separated", pattern="^(separated|mcq|true_false)$")
    num_questions: Optional[int] = Field(default=None, ge=1, le=50)


class GradeQuizRequest(BaseModel):
    answers: Dict[str, int]


class AIConfigRequest(BaseModel):
    provider: str = Field(default="mock", pattern="^(mock|gemini|openai|llama|ollama)$")
    api_key: Optional[str] = None
    model_name: Optional[str] = None
    base_url: Optional[str] = None
    test_connection: bool = False


class ExplainQuestionRequest(BaseModel):
    question: str
    correct_answer: str
    user_answer: Optional[str] = None
    source_citation: Optional[str] = None


# --- Core System Status & RAG Routes ---

@app.get("/api/health")
def health_check():
    return {
        "ok": True,
        "static_exists": STATIC_DIR.exists(),
        "kb_docs": len(doc_store.documents),
        "provider": system.generator.provider,
    }


@app.get("/api/status")
def get_status():
    return {
        "status": "online",
        "system": "EduSwara RAG AI & Study Companion",
        "document_count": len(doc_store.documents),
        "dag_nodes": len(system.pipeline.components),
        "dag_connections": len(system.pipeline.connections),
        "llm_provider": system.generator.provider,
        "llm_model": system.generator.model_name,
        "llm_active": system.generator.is_llm_active()
    }


@app.get("/api/ai/config")
def get_ai_config():
    return {
        "provider": system.generator.provider,
        "model_name": system.generator.model_name,
        "base_url": system.generator.base_url,
        "llm_active": system.generator.is_llm_active(),
        "has_api_key": bool(system.generator.api_key),
        "available_providers": ["mock", "gemini", "openai", "llama", "ollama"]
    }


@app.post("/api/ai/config")
def update_ai_config(payload: AIConfigRequest):
    system.generator.configure(
        provider=payload.provider,
        api_key=payload.api_key,
        model_name=payload.model_name,
        base_url=payload.base_url
    )
    system.provider = system.generator.provider
    test_res = system.generator.test_connection() if payload.test_connection else {
        "ok": True,
        "provider": system.generator.provider,
        "model": system.generator.model_name,
        "message": f"AI provider set to {system.generator.provider} ({system.generator.model_name})."
    }
    return {
        **test_res,
        "llm_active": system.generator.is_llm_active(),
        "has_api_key": bool(system.generator.api_key)
    }


@app.get("/api/pipeline/topology")
def get_pipeline_topology():
    return system.pipeline.get_graph_topology().model_dump()


@app.get("/api/samples")
def get_sample_queries():
    samples_path = DATA_DIR / "sample_queries.json"
    if samples_path.exists():
        with open(samples_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


@app.get("/api/documents")
def get_documents():
    return [d.model_dump() for d in doc_store.get_all()]


@app.post("/api/documents")
def add_document(payload: AddDocumentRequest):
    if not payload.title.strip() or not payload.content.strip():
        raise HTTPException(status_code=400, detail="Title and content are required.")
    
    doc = doc_store.add_document(
        title=payload.title.strip(),
        content=payload.content.strip(),
        meta={"category": payload.category, "author": payload.author}
    )
    return {
        "message": "Document indexed successfully.",
        "document": doc.model_dump(),
        "total_documents": len(doc_store.documents)
    }


@app.post("/api/query")
def execute_query(payload: QueryRequest):
    q = payload.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if payload.mode == "naive":
        result = system.run_naive_rag(query=q)
    else:
        result = system.run_correct_rag(query=q, max_rewrites=payload.max_rewrites)
    return result


@app.post("/api/battle")
def execute_battle(payload: BattleRequest):
    q = payload.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    return system.run_battle(query=q)


# --- 🎓 Educational Study & Testing Routes ---

@app.post("/api/study/upload")
async def upload_study_document(
    file: Optional[UploadFile] = File(None),
    raw_text: Optional[str] = Form(None),
    doc_title: Optional[str] = Form(None),
    subject: Optional[str] = Form("General")
):
    """
    Ingests PDF, DOCX, TXT, or raw text, parses it, and indexes it into the vector store.
    """
    new_docs: List[Document] = []

    if file and file.filename:
        file_bytes = await file.read()
        new_docs = parser.process_file_bytes(
            file_bytes=file_bytes,
            filename=file.filename,
            subject=subject or "General"
        )
    elif raw_text and raw_text.strip():
        title = doc_title.strip() if doc_title else "Uploaded Study Notes"
        paragraphs = parser.parse_text(raw_text, filename=title)
        for i, p in enumerate(paragraphs):
            new_docs.extend(parser.chunk_text(
                p["text"],
                meta={"source": title, "subject": subject or "General", "section_num": i + 1},
                doc_id_prefix=f"doc_custom_{i+1}"
            ))
    else:
        raise HTTPException(status_code=400, detail="Please upload a supported file (.pdf, .docx, .pptx, .xlsx, .csv, .txt) or paste study text.")

    if not new_docs:
        raise HTTPException(status_code=400, detail="No readable content could be extracted from the document.")

    # Mark previously uploaded docs as no longer the latest upload, then tag new docs
    for existing in doc_store.get_all():
        if existing.meta.get("is_latest_upload"):
            existing.meta["is_latest_upload"] = False
    for d in new_docs:
        d.meta["is_uploaded"] = True
        d.meta["is_latest_upload"] = True

    # Index into document store
    doc_store.write_documents(new_docs)

    return {
        "message": f"Successfully parsed and indexed {len(new_docs)} document chunks.",
        "chunks_indexed": len(new_docs),
        "total_documents": len(doc_store.documents),
        "sample_chunks": [d.model_dump() for d in new_docs[:3]]
    }


@app.post("/api/study/generate-quiz")
def generate_quiz(payload: GenerateQuizRequest):
    """
    Dynamically generates a 30-40 question quiz based on the uploaded subject materials and difficulty level.
    """
    diff_cfg = study_engine.get_difficulty_config(payload.difficulty)
    questions = study_engine.generate_quiz(
        subject=payload.subject,
        num_questions=payload.num_questions,
        difficulty=payload.difficulty,
        question_type=payload.question_type
    )
    if not questions:
        raise HTTPException(status_code=400, detail="Please upload study documents first to generate a quiz.")
    
    # Cache for grading
    active_quiz_cache["latest"] = questions

    # Return questions with instant verification metadata for real-time exam portal
    client_questions = []
    for q in questions:
        client_questions.append({
            "id": q.id,
            "type": q.type,
            "question": q.question,
            "options": q.options,
            "correct_index": q.correct_index,
            "explanation": q.explanation,
            "source_citation": q.source_citation
        })

    return {
        "difficulty": payload.difficulty,
        "question_type": payload.question_type,
        "time_per_question": diff_cfg["time_per_question"],
        "total_questions": len(client_questions),
        "questions": client_questions
    }


@app.post("/api/study/grade-quiz")
def grade_quiz(payload: GradeQuizRequest):
    """
    Grades submitted quiz answers and provides grounded explanations and gap analysis.
    """
    active_questions = active_quiz_cache.get("latest")
    if not active_questions:
        raise HTTPException(status_code=400, detail="No active test found. Please generate a quiz first.")

    result = study_engine.grade_quiz(questions=active_questions, user_answers=payload.answers)
    return result.model_dump()


@app.get("/api/study/flashcards")
def get_flashcards(count: int = 6):
    """Generates high-yield study flashcards from uploaded documents."""
    cards = study_engine.generate_flashcards(max_cards=count)
    return [c.model_dump() for c in cards]


@app.get("/api/study/summary")
def get_study_summary():
    """Generates a structured revision summary and cheat sheet."""
    return study_engine.generate_study_summary()


@app.post("/api/study/explain")
def explain_quiz_question(payload: ExplainQuestionRequest):
    """Uses the CorrectRAG pipeline to explain why an exam answer is correct based on uploaded notes."""
    q_prompt = (
        f"Explain clearly why \"{payload.correct_answer}\" is the correct answer to: "
        f"\"{payload.question}\""
    )
    if payload.user_answer and payload.user_answer != payload.correct_answer:
        q_prompt += f" (and why \"{payload.user_answer}\" is incorrect)"
    rag_res = system.run_correct_rag(query=q_prompt, max_rewrites=1)
    return {
        "explanation": rag_res["answer"],
        "groundedness_score": rag_res["groundedness_score"],
        "provider": system.generator.provider,
        "citations": [s.get("title", "") for s in rag_res.get("retrieved_documents", [])],
    }


# Mount static assets
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/exam")
@app.get("/exam-portal")
def serve_exam():
    exam_file = STATIC_DIR / "exam.html"
    if exam_file.exists():
        return FileResponse(exam_file, headers={"Cache-Control": "no-store"})
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, headers={"Cache-Control": "no-store"})
    return JSONResponse({"message": "Exam portal static file missing."}, status_code=404)


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file, headers={"Cache-Control": "no-store"})
    return JSONResponse({"message": "EduSwara API is running."})
