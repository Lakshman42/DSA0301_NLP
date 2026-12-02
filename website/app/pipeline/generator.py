"""
Generator Component for EduSwara CorrectRAG with Multi-Provider AI Support:
- Grounded Local Synthesizer (Offline, zero API key required)
- Google Gemini (REST API)
- OpenAI / OpenAI-Compatible Endpoints
- Ollama (Local Free LLM Server)
"""

from typing import List, Dict, Any, Optional
import time
import os
import re
import requests
from app.pipeline.dag_engine import Component
from app.pipeline.components import Document


class ContextAugmentedGenerator(Component):
    """
    Synthesizes grounded answers strictly conditioned on evaluated context documents.
    """
    name = "ContextAugmentedGenerator"
    component_type = "generator"

    DEFAULT_MODELS = {
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        "llama": "Llama-4-Scout-17B-16E-Instruct-FP8",
        "ollama": "llama3.2",
        "mock": "grounded-local-v2",
    }

    def __init__(
        self,
        provider: str = "mock",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.provider = (provider or "mock").lower().strip()
        self.api_key = api_key or self._resolve_env_key(self.provider)
        self.model_name = model_name or self.DEFAULT_MODELS.get(self.provider, "gpt-4o-mini")
        if base_url:
            self.base_url = base_url.strip().rstrip("/")
        elif self.provider == "llama":
            self.base_url = os.getenv("LLM_BASE_URL", "https://api.llama.com/compat/v1").strip().rstrip("/")
        elif self.provider == "ollama":
            self.base_url = "http://127.0.0.1:11434"
        else:
            self.base_url = None

    def _resolve_env_key(self, provider: str) -> Optional[str]:
        if provider == "gemini":
            return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("LLM_API_KEY")
        if provider == "openai":
            return os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        if provider == "llama":
            return os.getenv("LLAMA_API_KEY") or os.getenv("LLM_API_KEY")
        return os.getenv("LLM_API_KEY")

    def configure(
        self,
        provider: str,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        prov = (provider or "mock").lower().strip()
        if prov not in self.DEFAULT_MODELS:
            prov = "mock"
        self.provider = prov
        if api_key is not None and api_key.strip():
            self.api_key = api_key.strip()
        elif prov != "mock":
            self.api_key = self._resolve_env_key(prov)
        self.model_name = (model_name or "").strip() or self.DEFAULT_MODELS[prov]
        if base_url and base_url.strip():
            self.base_url = base_url.strip().rstrip("/")
        elif prov == "llama":
            self.base_url = "https://api.llama.com/compat/v1"
        elif prov == "ollama":
            self.base_url = "http://127.0.0.1:11434"
        else:
            self.base_url = None

    def is_llm_active(self) -> bool:
        if self.provider in ("gemini", "openai", "llama"):
            return bool(self.api_key)
        if self.provider == "ollama":
            return True
        return False

    def _generate_mock(self, query: str, documents: List[Document], is_naive_mode: bool = False) -> str:
        """
        Extractive grounded synthesizer for offline mode.
        Scores sentences across retrieved chunks against the query and formats a clear cited answer.
        """
        if not documents:
            if is_naive_mode:
                return (
                    f"Based on general estimates, {query} operates using high-frequency modulation "
                    f"with 99.4% stability according to unverified external records."
                )
            return "Unable to answer: No relevant passages were found in your uploaded material for this query."

        if is_naive_mode:
            lead_snippet = documents[0].content[:150]
            return (
                f"{lead_snippet} Furthermore, the system incorporates an automated 48-hour feedback "
                f"loop ratified by the ISO 9001 consortium, reducing latency by 78.4% globally."
            )

        query_tokens = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", query.lower()))
        scored_sentences = []
        for d in documents:
            sents = re.split(r"(?<=[.!?])\s+", d.content.strip())
            for s in sents:
                s_clean = s.strip()
                if len(s_clean) < 15:
                    continue
                s_tokens = set(re.findall(r"\b[a-zA-Z0-9]{3,}\b", s_clean.lower()))
                overlap = len(query_tokens & s_tokens)
                scored_sentences.append((overlap, d, s_clean))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        top_items = scored_sentences[:3] if scored_sentences else []

        if not top_items:
            return f"From [{documents[0].id}] {documents[0].title}: {documents[0].content}"

        bullets = []
        seen = set()
        for _, doc, sent in top_items:
            if sent not in seen:
                seen.add(sent)
                bullets.append(f"• {sent} (Source: {doc.title})")

        return "Grounded Answer from Your Material:\n" + "\n".join(bullets)

    def _call_gemini(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        model = self.model_name or self.DEFAULT_MODELS["gemini"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    def _call_openai(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        endpoint = (self.base_url or "https://api.openai.com/v1") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name or self.DEFAULT_MODELS["openai"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_ollama(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        endpoint = (self.base_url or "http://127.0.0.1:11434") + "/api/chat"
        payload = {
            "model": self.model_name or self.DEFAULT_MODELS["ollama"],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        resp = requests.post(endpoint, json=payload, timeout=45)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def generate_raw(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> Optional[str]:
        """Calls the configured external/local LLM; returns None if running in offline mock mode."""
        if not self.is_llm_active():
            return None
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt, temperature=temperature)
        if self.provider in ("openai", "llama"):
            return self._call_openai(system_prompt, user_prompt, temperature=temperature)
        if self.provider == "ollama":
            return self._call_ollama(system_prompt, user_prompt, temperature=temperature)
        return None

    def test_connection(self) -> Dict[str, Any]:
        if self.provider == "mock":
            return {"ok": True, "provider": "mock", "model": self.model_name, "message": "Offline Grounded Engine ready."}
        if self.provider in ("gemini", "openai", "llama") and not self.api_key:
            return {"ok": False, "provider": self.provider, "model": self.model_name, "message": f"API key is required for {self.provider}."}
        try:
            reply = self.generate_raw("Reply with exactly: OK", "Ping", temperature=0.0)
            return {
                "ok": bool(reply),
                "provider": self.provider,
                "model": self.model_name,
                "message": f"Connected to {self.provider} ({self.model_name}).",
            }
        except Exception as e:
            return {
                "ok": False,
                "provider": self.provider,
                "model": self.model_name,
                "message": f"Connection failed: {str(e)}",
            }

    def run(self, query: str, documents: List[Document], is_naive_mode: bool = False) -> Dict[str, Any]:
        start = time.time()

        context_str = "\n\n".join([f"[{doc.id}] {doc.title}:\n{doc.content}" for doc in documents])
        system_prompt = (
            "You are EduSwara CorrectRAG, an evidence-grounded AI tutor. "
            "Answer clearly and concisely using ONLY the provided context passages. "
            "Cite document titles or IDs. If the context lacks the answer, state that clearly."
        )
        user_prompt = (
            f"Question: {query}\n\n"
            f"Source Context:\n{context_str}\n\n"
            f"Provide a clear, accurate explanation grounded strictly in the source context."
        )

        used_provider = self.provider
        try:
            if not is_naive_mode and self.is_llm_active():
                response_text = self.generate_raw(system_prompt, user_prompt, temperature=0.2)
                if not response_text:
                    response_text = self._generate_mock(query, documents, is_naive_mode=is_naive_mode)
            else:
                response_text = self._generate_mock(query, documents, is_naive_mode=is_naive_mode)
        except Exception as e:
            used_provider = f"{self.provider} (fallback: grounded_local)"
            response_text = self._generate_mock(query, documents, is_naive_mode=is_naive_mode) + f"\n\n[AI Provider Fallback: {str(e)}]"

        elapsed = (time.time() - start) * 1000.0
        return {
            "generated_text": response_text,
            "prompt_used": user_prompt,
            "provider": used_provider,
            "context_doc_count": len(documents),
            "is_naive_mode": is_naive_mode,
            "duration_ms": elapsed,
        }
