"""
RAG-Powered Study & Testing Engine.
Generates high-yield, concept-focused quizzes with grounded citations,
separated by question type (MCQs first, True/False second), zero hallucination,
and full topic context for efficient learning.
"""

from typing import List, Dict, Any, Optional, Tuple
import json
import random
import time
import re
from pydantic import BaseModel, Field
from app.pipeline.components import InMemoryDocumentStore, Document
from app.pipeline.generator import ContextAugmentedGenerator


class QuizQuestion(BaseModel):
    id: str
    type: str  # "mcq" or "true_false"
    question: str
    options: List[str]
    correct_index: int
    explanation: str
    source_citation: str
    source_doc_id: str


class Flashcard(BaseModel):
    id: str
    term: str
    definition: str
    key_takeaway: str
    source_citation: str


class QuizSubmission(BaseModel):
    answers: Dict[str, int]  # { "q_1": 2, "q_2": 0 }


class GradedQuestion(BaseModel):
    question_id: str
    question: str
    user_choice: int
    correct_choice: int
    is_correct: bool
    explanation: str
    source_citation: str


class QuizResult(BaseModel):
    total_questions: int
    score: int
    percentage: float
    grade_letter: str
    results: List[GradedQuestion]
    knowledge_gaps: List[str]
    revision_pointers: List[str]


class StudyEngine:
    """Manages conceptual test generation, grading, flashcards, and grounded summaries."""

    DIFFICULTY_CONFIG: Dict[str, Dict[str, int]] = {
        "easy": {"count": 30, "time_per_question": 35},
        "medium": {"count": 35, "time_per_question": 25},
        "hard": {"count": 40, "time_per_question": 20},
    }

    # Words that should NEVER be tested as standalone blank answers
    GENERIC_SKIP_WORDS = {
        "with", "that", "this", "from", "their", "there", "which", "about",
        "using", "these", "those", "where", "while", "after", "before", "when",
        "into", "through", "during", "above", "below", "between", "both", "each",
        "more", "most", "other", "some", "such", "only", "same", "than", "very",
        "have", "been", "were", "will", "would", "could", "should", "also",
        "system", "systems", "allows", "provide", "provides", "based", "often",
        "contains", "includes", "table", "sheet", "section", "document", "notes",
        "page", "patients", "patient", "layer", "accumulated", "unchanged",
        "primary", "effective", "large", "small", "high", "low", "causes",
        "errors", "techniques", "method", "methods", "process", "approach",
        "value", "values", "level", "levels", "number", "amount", "time", "times",
        "example", "examples", "result", "results", "study", "studies", "material",
        "first-line", "transient", "temporary", "temporarily", "standard",
        "common", "general", "various", "several", "multiple", "specific",
        "certain", "different", "similar", "important", "major", "minor", "main",
        "avoid", "taking", "reach", "origin", "reach", "swing", "around", "safely",
        "return", "enter", "instead", "executes", "bounded", "operate", "shunted",
        "extending", "refocusing", "suppress", "mitigated", "mitigates"
    }

    PRONOUN_STARTS = ("it ", "its ", "they ", "their ", "this ", "these ", "that ", "those ", "such ")

    def __init__(self, doc_store: InMemoryDocumentStore, generator: Optional[ContextAugmentedGenerator] = None):
        self.doc_store = doc_store
        self.generator = generator

    def _generate_quiz_with_ai(
        self,
        target_docs: List[Document],
        mcq_goal: int,
        tf_goal: int,
        level: str
    ) -> Tuple[List[QuizQuestion], List[QuizQuestion]]:
        """Uses the configured AI provider to create conceptual, non-hallucinated MCQs and True/False items."""
        if not self.generator or not self.generator.is_llm_active():
            return [], []

        context_blocks = []
        for d in target_docs[:12]:
            context_blocks.append(f"[DOC:{d.id}] Title: {d.title}\n{d.content[:900]}")
        context_text = "\n\n".join(context_blocks)

        system_prompt = (
            "You are an expert educational assessment designer. "
            "Generate strictly factual, clear, non-hallucinated exam questions grounded ONLY in the provided material. "
            "Every question must include full topic context (no unexplained pronouns like 'It' or 'They'). "
            "Return ONLY valid JSON with no markdown fences."
        )
        user_prompt = (
            f"Difficulty Level: {level.upper()}\n"
            f"Generate EXACTLY {mcq_goal} Multiple-Choice Questions (type='mcq', 4 distinct options) "
            f"and {tf_goal} True/False Questions (type='true_false', options=['True', 'False']).\n"
            f"Return JSON object: {{\"questions\": [{{\"type\": \"mcq\"|\"true_false\", \"question\": \"...\", "
            f"\"options\": [...], \"correct_index\": 0, \"explanation\": \"Verbatim proof from text\", "
            f"\"source_citation\": \"Document Title\", \"source_doc_id\": \"doc_id\"}}]}}\n\n"
            f"Study Material:\n{context_text}"
        )

        try:
            raw = self.generator.generate_raw(system_prompt, user_prompt, temperature=0.25)
            if not raw:
                return [], []
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
            parsed = json.loads(cleaned)
            items = parsed.get("questions", []) if isinstance(parsed, dict) else []

            ai_mcqs: List[QuizQuestion] = []
            ai_tfs: List[QuizQuestion] = []
            default_doc = target_docs[0]

            for item in items:
                q_type = item.get("type", "mcq")
                q_text = str(item.get("question", "")).strip()
                options = [str(o).strip() for o in item.get("options", [])]
                c_idx = int(item.get("correct_index", 0))
                expl = str(item.get("explanation", "")).strip()
                cit = str(item.get("source_citation", default_doc.title)).strip()
                doc_id = str(item.get("source_doc_id", default_doc.id)).strip()

                if not q_text or not expl:
                    continue

                if q_type == "true_false":
                    options = ["True", "False"]
                    if c_idx not in (0, 1):
                        continue
                    ai_tfs.append(QuizQuestion(
                        id=f"ai_tf_{len(ai_tfs)+1}",
                        type="true_false",
                        question=q_text,
                        options=options,
                        correct_index=c_idx,
                        explanation=expl,
                        source_citation=cit,
                        source_doc_id=doc_id,
                    ))
                else:
                    if len(options) != 4 or len(set(o.lower() for o in options)) != 4 or not (0 <= c_idx < 4):
                        continue
                    correct_opt = options[c_idx]
                    random.shuffle(options)
                    new_idx = options.index(correct_opt)
                    ai_mcqs.append(QuizQuestion(
                        id=f"ai_mcq_{len(ai_mcqs)+1}",
                        type="mcq",
                        question=q_text,
                        options=options,
                        correct_index=new_idx,
                        explanation=expl,
                        source_citation=cit,
                        source_doc_id=doc_id,
                    ))
            return ai_mcqs, ai_tfs
        except Exception:
            return [], []

    def get_difficulty_config(self, difficulty: str = "medium") -> Dict[str, int]:
        level = (difficulty or "medium").lower().strip()
        return self.DIFFICULTY_CONFIG.get(level, self.DIFFICULTY_CONFIG["medium"])

    def _short_topic(self, doc: Document) -> str:
        title = (doc.title or doc.meta.get("source", "Study Material")).strip()
        title = re.sub(r"\.(pdf|docx|doc|pptx|ppt|xlsx|xls|csv|txt)$", "", title, flags=re.IGNORECASE)
        if len(title) > 55:
            title = title[:52].rsplit(" ", 1)[0] + "..."
        return title

    def _extract_subject_phrase(self, sentence: str) -> Optional[str]:
        # Try to capture the leading noun phrase before the main verb
        m = re.match(
            r"^([A-Z][A-Za-z0-9_./()\s-]{2,48}?)\s+(?:is|are|was|were|operates|operate|mitigates|mitigate|can|will|must|uses|use|executes|extends|reduces)\b",
            sentence
        )
        if m:
            subj = m.group(1).strip()
            if not subj.lower().startswith(self.PRONOUN_STARTS) and len(subj.split()) <= 6:
                return subj
        return None

    def _contextualize_sentence(self, sentence: str, prev_subject: Optional[str], topic: str) -> str:
        low = sentence.lower()
        if low.startswith("it "):
            subj = prev_subject or topic
            return f"{subj} {sentence[3:]}"
        if low.startswith("its "):
            subj = prev_subject or topic
            return f"{subj}'s {sentence[4:]}"
        if low.startswith("they "):
            subj = prev_subject or topic
            return f"{subj} {sentence[5:]}"
        if low.startswith("their "):
            subj = prev_subject or topic
            return f"In {topic}, their {sentence[6:]}"
        if low.startswith(("this ", "these ", "such ")):
            return f"In {topic}, {sentence[0].lower() + sentence[1:]}"
        return sentence

    def _extract_key_sentences(self, text: str) -> List[str]:
        lines = re.split(r"[\r\n]+|(?<=[.!?])\s+(?=[A-Z0-9])", text)
        sentences: List[str] = []
        for line in lines:
            cleaned = re.sub(r"^[\s•\-\*\d\.)]+", "", line).strip()
            if 22 <= len(cleaned) <= 280:
                sentences.append(cleaned)
            elif len(cleaned) > 280:
                sub_parts = re.split(r"(?<=[.;])\s+", cleaned)
                for part in sub_parts:
                    p = part.strip()
                    if 22 <= len(p) <= 280:
                        sentences.append(p)
        return sentences

    def _extract_technical_phrases(self, docs: List[Document]) -> List[str]:
        """Extracts meaningful domain terms and multi-word technical concepts (no generic words)."""
        phrases: List[str] = []
        seen = set()

        for d in docs:
            # Multi-word capitalized/technical phrases, parenthetical acronyms, or hyphenated domain terms
            multi = re.findall(
                r"\b(?:[A-Z][a-zA-Z0-9_-]+(?:\s+[A-Z0-9][a-zA-Z0-9_-]+){1,3}|[A-Za-z0-9]+-[A-Za-z0-9-]+(?:\s+[a-zA-Z0-9_-]+)?|[A-Z]{2,}[0-9-]*)\b",
                d.content
            )
            single = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{3,}\b|\b[a-z]{6,}\b", d.content)
            for p in multi + single:
                p_clean = p.strip(".,;:()\"'")
                pl = p_clean.lower()
                if (
                    len(p_clean) >= 3
                    and pl not in self.GENERIC_SKIP_WORDS
                    and not pl.startswith(self.PRONOUN_STARTS)
                    and not pl.isdigit()
                    and pl not in seen
                ):
                    seen.add(pl)
                    phrases.append(p_clean)
        return phrases

    def _pick_distractors(
        self,
        correct_opt: str,
        pool: List[str],
        seed: int,
        count: int = 3,
        hard_mode: bool = False,
        exclude_text: str = ""
    ) -> List[str]:
        ex_low = exclude_text.lower() if exclude_text else ""
        c_low = correct_opt.lower()

        candidates = [
            item for item in pool
            if item.lower() != c_low
            and item.lower() not in c_low
            and c_low not in item.lower()
            and (not ex_low or item.lower() not in ex_low)
        ]
        if len(candidates) < count:
            candidates = [
                item for item in pool
                if item.lower() != c_low
                and item.lower() not in c_low
                and c_low not in item.lower()
            ]

        if hard_mode and candidates:
            t_len = len(correct_opt)
            candidates.sort(key=lambda v: abs(len(v) - t_len))

        chosen: List[str] = []
        seen = {c_low}
        if candidates:
            start = (seed * 3) % len(candidates)
            rotated = candidates[start:] + candidates[:start]
            for cand in rotated:
                if cand.lower() not in seen:
                    seen.add(cand.lower())
                    chosen.append(cand)
                if len(chosen) >= count:
                    break

        fallback_pool = [
            "Heuristic Calibration", "Distributed Consensus", "Protocol Verification",
            "Adaptive Tokenization", "State Synchronization", "Semantic Indexing"
        ]
        for fb in fallback_pool:
            if len(chosen) >= count:
                break
            if fb.lower() not in seen:
                seen.add(fb.lower())
                chosen.append(fb)
        return chosen[:count]

    def _build_mcq_options(self, correct_opt: str, distractors: List[str], seed: int = 0) -> Tuple[List[str], int]:
        options = [correct_opt] + distractors[:3]
        random.shuffle(options)
        correct_idx = options.index(correct_opt)
        return options, correct_idx

    def _make_false_statement(self, sentence: str, vocab_pool: List[str], seed: int) -> str:
        # 1. Clean auxiliary/modal verb negation
        aux_match = re.search(r"\b(is|are|was|were|can|will|should|must|has|have)\b(?!\s+not\b)", sentence)
        if aux_match:
            word = aux_match.group(1)
            replacement = "cannot" if word == "can" else f"{word} not"
            return sentence[:aux_match.start()] + replacement + sentence[aux_match.end():]

        # 2. Swap a numeric value cleanly (e.g. Layer 4 -> Layer 7, 10-fold -> 2-fold)
        num_match = re.search(r"\b(\d+)\b", sentence)
        if num_match:
            orig_num = int(num_match.group(1))
            alt_num = orig_num + 3 if orig_num < 10 else max(1, orig_num // 2)
            return sentence[:num_match.start()] + str(alt_num) + sentence[num_match.end():]

        # 3. Clean grammatical inversion (avoid ungrammatical random word swaps)
        trimmed = sentence.rstrip(".")
        if seed % 2 == 0:
            return f"The material states that \"{trimmed}\" does NOT apply in practice."
        return f"According to the material, the claim that \"{trimmed}\" is considered incorrect."

    def generate_quiz(
        self,
        subject: Optional[str] = None,
        num_questions: Optional[int] = None,
        difficulty: str = "medium",
        question_type: str = "separated"
    ) -> List[QuizQuestion]:
        docs = self.doc_store.get_all()
        if not docs:
            return []

        level = (difficulty or "medium").lower().strip()
        if level not in self.DIFFICULTY_CONFIG:
            level = "medium"
        target_count = self.DIFFICULTY_CONFIG[level]["count"]
        if num_questions is not None and 30 <= int(num_questions) <= 40:
            target_count = int(num_questions)

        q_mode = (question_type or "separated").lower().strip()
        if q_mode not in ("separated", "mcq", "true_false"):
            q_mode = "separated"

        # Prioritize latest user-uploaded documents if any exist
        latest_docs = [d for d in docs if d.meta.get("is_latest_upload")]
        uploaded_docs = [d for d in docs if d.meta.get("is_uploaded")]
        base_pool = latest_docs or uploaded_docs or docs

        target_docs = [
            d for d in base_pool
            if not subject or d.meta.get("subject", "").lower() == subject.lower()
        ]
        if not target_docs:
            target_docs = base_pool

        vocab_pool = self._extract_technical_phrases(target_docs)
        if len(vocab_pool) < 12:
            for extra in self._extract_technical_phrases(docs):
                if extra.lower() not in {v.lower() for v in vocab_pool}:
                    vocab_pool.append(extra)

        # Build contextualized (doc, raw_sentence, clear_sentence, topic, citation) items
        corpus_items = []
        for doc in target_docs:
            topic = self._short_topic(doc)
            citation_loc = f"{doc.title} (Section {doc.meta.get('section_num', doc.meta.get('page', 1))})"
            prev_subj: Optional[str] = None
            for raw_sent in self._extract_key_sentences(doc.content):
                clear_sent = self._contextualize_sentence(raw_sent, prev_subj, topic)
                subj = self._extract_subject_phrase(clear_sent) or self._extract_subject_phrase(raw_sent)
                if subj:
                    prev_subj = subj
                corpus_items.append((doc, raw_sent, clear_sent, topic, citation_loc))

        if not corpus_items:
            return []

        mcq_questions: List[QuizQuestion] = []
        tf_questions: List[QuizQuestion] = []
        seen_prompts = set()
        hard_mode = (level == "hard")

        if q_mode == "mcq":
            mcq_goal, tf_goal = target_count, 0
        elif q_mode == "true_false":
            mcq_goal, tf_goal = 0, target_count
        else:
            mcq_goal = round(target_count * 0.7)
            tf_goal = target_count - mcq_goal

        if self.generator and self.generator.is_llm_active():
            ai_mcqs, ai_tfs = self._generate_quiz_with_ai(target_docs, mcq_goal, tf_goal, level)
            for mq in ai_mcqs:
                if len(mcq_questions) < target_count:
                    seen_prompts.add(mq.question.lower()[:45])
                    mcq_questions.append(mq)
            for tq in ai_tfs:
                if len(tf_questions) < target_count:
                    seen_prompts.add(tq.question.lower()[:45])
                    tf_questions.append(tq)

        def add_mcq(q_text: str, options: List[str], correct_idx: int, explanation: str, citation: str, doc_id: str, dedup_key: str) -> bool:
            if len(mcq_questions) >= target_count or dedup_key in seen_prompts:
                return False
            if len(set(o.lower().strip() for o in options)) != len(options):
                return False
            seen_prompts.add(dedup_key)
            mcq_questions.append(QuizQuestion(
                id=f"mcq_{len(mcq_questions) + 1}",
                type="mcq",
                question=q_text,
                options=options,
                correct_index=correct_idx,
                explanation=explanation,
                source_citation=citation,
                source_doc_id=doc_id
            ))
            return True

        def add_tf(q_text: str, correct_idx: int, explanation: str, citation: str, doc_id: str, dedup_key: str) -> bool:
            if len(tf_questions) >= target_count or dedup_key in seen_prompts:
                return False
            seen_prompts.add(dedup_key)
            tf_questions.append(QuizQuestion(
                id=f"tf_{len(tf_questions) + 1}",
                type="true_false",
                question=q_text,
                options=["True", "False"],
                correct_index=correct_idx,
                explanation=explanation,
                source_citation=citation,
                source_doc_id=doc_id
            ))
            return True

        # Pre-extract structured facts (definitions, mechanisms, causes, descriptions) for distractor pools
        definitions_pool: List[str] = []
        mechanisms_pool: List[str] = []
        causes_pool: List[str] = []
        subject_pool: List[str] = []
        sentence_pool: List[str] = [item[2] for item in corpus_items]

        for _, _, clear_sent, _, _ in corpus_items:
            dm = re.match(r"^([A-Z][A-Za-z0-9_.'\s-]{2,42}?)\s+(?:is|are)\s+(.+)$", clear_sent)
            if dm:
                subj = dm.group(1).strip()
                defn = dm.group(2).strip().rstrip(".")
                if not subj.lower().startswith(self.PRONOUN_STARTS) and len(defn) >= 18:
                    subject_pool.append(subj)
                    definitions_pool.append(defn[0].upper() + defn[1:])

            mm = re.search(r"(?:operates via|works via|mitigated via|mitigated through|uses|executes|extends)\s+(.+)$", clear_sent)
            if mm:
                mech = mm.group(1).strip().rstrip(".")
                if len(mech) >= 12:
                    mechanisms_pool.append(mech[0].upper() + mech[1:])

            cm = re.search(r"(?:due to|caused by|because of|can cause|primary causes of|risk of)\s+(.+)$", clear_sent)
            if cm:
                cause = cm.group(1).strip().rstrip(".")
                if len(cause) >= 10:
                    causes_pool.append(cause[0].upper() + cause[1:])

        # --- PART A: CONCEPTUAL & EDUCATIONAL MULTIPLE CHOICE QUESTIONS ---
        if q_mode in ("separated", "mcq"):
            # Pass 1: Definition Questions ("What is [Concept]?" and "Which concept is defined as...?")
            for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                if len(mcq_questions) >= target_count:
                    break
                dm = re.match(r"^([A-Z][A-Za-z0-9_.'\s-]{2,42}?)\s+(is|are)\s+(.+)$", clear_sent)
                if dm:
                    concept = dm.group(1).strip()
                    defn = dm.group(3).strip().rstrip(".")
                    if not concept.lower().startswith(self.PRONOUN_STARTS) and len(defn) >= 18 and len(concept.split()) <= 6:
                        defn_cap = defn[0].upper() + defn[1:]
                        # 1A: "What is [Concept]?"
                        distractors_def = self._pick_distractors(defn_cap, definitions_pool + mechanisms_pool, idx + 1, 3, hard_mode=hard_mode)
                        if len(distractors_def) == 3:
                            opts, corr = self._build_mcq_options(defn_cap, distractors_def, len(mcq_questions))
                            add_mcq(
                                f"In {topic}, how is \"{concept}\" described?",
                                opts,
                                corr,
                                f"Source fact: \"{clear_sent}\"",
                                citation_loc,
                                doc.id,
                                f"whatis_{concept.lower()}"
                            )
                        # 1B: "Which concept is [definition]?"
                        if len(mcq_questions) < target_count:
                            distractors_subj = self._pick_distractors(concept, subject_pool + vocab_pool, idx + 4, 3, hard_mode=hard_mode, exclude_text=defn)
                            opts, corr = self._build_mcq_options(concept, distractors_subj, len(mcq_questions))
                            add_mcq(
                                f"Which concept in {topic} {dm.group(2)} {defn}?",
                                opts,
                                corr,
                                f"Confirmed in {citation_loc}: \"{clear_sent}\"",
                                citation_loc,
                                doc.id,
                                f"whichis_{concept.lower()}_{defn[:20]}"
                            )

            # Pass 2: Mechanism / Method / Action Questions ("How does X work / get mitigated?")
            for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                if len(mcq_questions) >= target_count:
                    break
                mm = re.search(
                    r"^([A-Z][A-Za-z0-9_.'()\s-]{2,50}?)\s+(operates via|operate via|are mitigated (?:via|through)|is mitigated (?:via|through)|uses|use|executes|extends|reduces|prevents)\s+(.+)$",
                    clear_sent
                )
                if mm:
                    actor = mm.group(1).strip()
                    verb = mm.group(2).strip()
                    target_phrase = mm.group(3).strip().rstrip(".")
                    if not actor.lower().startswith(self.PRONOUN_STARTS) and len(target_phrase) >= 12:
                        target_cap = target_phrase[0].upper() + target_phrase[1:]
                        distractors = self._pick_distractors(target_cap, mechanisms_pool + definitions_pool + causes_pool, idx + 2, 3, hard_mode=hard_mode)
                        if len(distractors) == 3:
                            opts, corr = self._build_mcq_options(target_cap, distractors, len(mcq_questions))
                            if "mitigated" in verb:
                                aux = "is" if verb.startswith("is ") else "are"
                                q_stem = f"According to {topic}, how {aux} \"{actor}\" mitigated?"
                            elif verb in ("operates via", "operate via"):
                                q_stem = f"According to {topic}, how do \"{actor}\" operate?"
                            else:
                                q_stem = f"According to {topic}, what does \"{actor}\" {verb.rstrip('s')}?"
                            add_mcq(
                                q_stem,
                                opts,
                                corr,
                                f"Verified from text: \"{clear_sent}\"",
                                citation_loc,
                                doc.id,
                                f"mech_{actor.lower()}_{verb}"
                            )

            # Pass 3: Cause, Effect & Precaution Questions
            for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                if len(mcq_questions) >= target_count:
                    break
                cm = re.search(
                    r"^(.{8,75}?)\s+(?:is|are|can)?\s*(bounded by|caused by|due to|can cause|must (?:temporarily )?withhold|avoids?)\s+(.+)$",
                    clear_sent
                )
                if cm:
                    lead = cm.group(1).strip()
                    rel = cm.group(2).strip()
                    outcome = cm.group(3).strip().rstrip(".")
                    # Avoid duplicating topic prefix inside lead
                    if lead.lower().startswith(f"in {topic.lower()}, "):
                        lead = lead[len(f"in {topic}, "):].strip()
                        lead = lead[0].upper() + lead[1:] if lead else lead
                    if not lead.lower().startswith(self.PRONOUN_STARTS) and len(outcome) >= 12:
                        if "withhold" in rel:
                            outcome = f"Temporarily withhold {outcome}"
                        out_cap = outcome[0].upper() + outcome[1:]
                        distractors = self._pick_distractors(out_cap, causes_pool + mechanisms_pool + definitions_pool, idx + 6, 3, hard_mode=hard_mode)
                        if len(distractors) == 3:
                            opts, corr = self._build_mcq_options(out_cap, distractors, len(mcq_questions))
                            if "withhold" in rel:
                                q_stem = f"In {topic}, what precaution is required for \"{lead}\"?"
                            elif "cause" in rel or "due to" in rel:
                                q_stem = f"In {topic}, what causes or results from \"{lead}\"?"
                            else:
                                q_stem = f"In {topic}, what directly constrains \"{lead}\"?"
                            add_mcq(
                                q_stem,
                                opts,
                                corr,
                                f"Confirmed in {citation_loc}: \"{clear_sent}\"",
                                citation_loc,
                                doc.id,
                                f"cause_{lead[:25].lower()}"
                            )

            # Pass 4: Statement Comprehension ("Which statement accurately reflects [Topic]?")
            for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                if len(mcq_questions) >= target_count:
                    break
                if len(clear_sent) < 35:
                    continue
                false_variants: List[str] = []
                for offset in (1, 3, 7):
                    variant = self._make_false_statement(clear_sent, vocab_pool, idx + offset)
                    if variant != clear_sent and variant not in false_variants:
                        false_variants.append(variant)
                # Pad with modified facts from other sentences if needed
                other_sents = [self._make_false_statement(s, vocab_pool, idx + i) for i, s in enumerate(sentence_pool) if s != clear_sent]
                for osent in other_sents:
                    if len(false_variants) >= 3:
                        break
                    if osent not in false_variants and osent != clear_sent:
                        false_variants.append(osent)
                if len(false_variants) >= 3:
                    opts, corr = self._build_mcq_options(clear_sent, false_variants[:3], len(mcq_questions))
                    add_mcq(
                        f"Which of the following statements is accurately supported by \"{topic}\"?",
                        opts,
                        corr,
                        f"Exact supported fact: \"{clear_sent}\"",
                        citation_loc,
                        doc.id,
                        f"comprehend_{clear_sent[:35]}"
                    )

            # Pass 5: Topic / Section Association ("Which topic covers this principle?")
            unique_topics: List[str] = []
            for d in target_docs:
                t = self._short_topic(d)
                if t not in unique_topics:
                    unique_topics.append(t)
            if len(unique_topics) >= 4:
                for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                    if len(mcq_questions) >= target_count:
                        break
                    other_topics = [t for t in unique_topics if t != topic]
                    if len(other_topics) >= 3:
                        start = len(mcq_questions) % len(other_topics)
                        rotated = other_topics[start:] + other_topics[:start]
                        opts, corr = self._build_mcq_options(topic, rotated[:3], len(mcq_questions))
                        add_mcq(
                            f"Which section or topic in your study material explains: \"{clear_sent}\"?",
                            opts,
                            corr,
                            f"Covered in \"{doc.title}\".",
                            citation_loc,
                            doc.id,
                            f"topic_{clear_sent[:35]}"
                        )

            # Pass 6: Contextual Key-Term Recall (ONLY strong technical/proper nouns, WITH full context)
            for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                if len(mcq_questions) >= target_count:
                    break
                # Match high-value technical terms/acronyms/numbers only (never generic words)
                tech_terms = [
                    p for p in vocab_pool
                    if re.search(r"\b" + re.escape(p) + r"\b", clear_sent)
                    and p.lower() not in self.GENERIC_SKIP_WORDS
                    and (p[0].isupper() or "-" in p or any(c.isdigit() for c in p) or len(p) >= 8)
                ]
                for term in tech_terms[:2]:
                    if len(mcq_questions) >= target_count:
                        break
                    pat = re.compile(r"\b" + re.escape(term) + r"\b")
                    m = pat.search(clear_sent)
                    # Only blank interior high-value technical terms (keep sentence subject intact!)
                    if m and m.start() > 0:
                        masked = pat.sub("___________", clear_sent, count=1)
                        distractors = self._pick_distractors(term, vocab_pool, idx + len(mcq_questions) + 5, 3, hard_mode=hard_mode, exclude_text=clear_sent)
                        opts, corr = self._build_mcq_options(term, distractors, len(mcq_questions))
                        add_mcq(
                            f"Regarding {topic}, complete the key technical term: \"{masked}\"",
                            opts,
                            corr,
                            f"Verified from source: \"{clear_sent}\"",
                            citation_loc,
                            doc.id,
                            f"keyterm_{term.lower()}_{clear_sent[:25]}"
                        )

        # --- PART B: TRUE / FALSE QUESTIONS (ALL SELF-CONTAINED WITH FULL CONTEXT) ---
        if q_mode in ("separated", "true_false"):
            for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                if len(tf_questions) >= target_count:
                    break
                if len(clear_sent) < 25:
                    continue
                is_true = (idx % 2 == 0)
                if is_true:
                    add_tf(
                        f"True or False based on {topic}: \"{clear_sent}\"",
                        0,
                        f"True. Directly stated in {citation_loc}: \"{clear_sent}\"",
                        citation_loc,
                        doc.id,
                        f"tf_true_{clear_sent[:45]}"
                    )
                else:
                    altered = self._make_false_statement(clear_sent, vocab_pool, idx + 7)
                    add_tf(
                        f"True or False based on {topic}: \"{altered}\"",
                        1,
                        f"False. The document states: \"{clear_sent}\"",
                        citation_loc,
                        doc.id,
                        f"tf_false_{clear_sent[:45]}"
                    )

            # Second pass for True/False if more needed
            if len(tf_questions) < target_count:
                for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                    if len(tf_questions) >= target_count:
                        break
                    if len(clear_sent) < 25:
                        continue
                    if idx % 2 == 0:
                        altered = self._make_false_statement(clear_sent, vocab_pool, idx + 19)
                        add_tf(
                            f"True or False based on {topic}: \"{altered}\"",
                            1,
                            f"False. The document states: \"{clear_sent}\"",
                            citation_loc,
                            doc.id,
                            f"tf_false_{clear_sent[:45]}"
                        )
                    else:
                        add_tf(
                            f"True or False based on {topic}: \"{clear_sent}\"",
                            0,
                            f"True. Directly stated in {citation_loc}: \"{clear_sent}\"",
                            citation_loc,
                            doc.id,
                            f"tf_true_{clear_sent[:45]}"
                        )

            # Third pass for True/False-only mode on compact docs
            if q_mode == "true_false" and len(tf_questions) < target_count:
                for idx, (doc, raw_sent, clear_sent, topic, citation_loc) in enumerate(corpus_items):
                    if len(tf_questions) >= target_count:
                        break
                    doc_terms = [
                        p for p in vocab_pool
                        if re.search(r"\b" + re.escape(p) + r"\b", clear_sent) and (p[0].isupper() or len(p) >= 7)
                    ]
                    for t in doc_terms[:2]:
                        if len(tf_questions) >= target_count:
                            break
                        if idx % 2 == 0:
                            add_tf(
                                f"True or False: \"{topic}\" covers the concept of \"{t}\".",
                                0,
                                f"True. \"{t}\" is discussed in {citation_loc}: \"{clear_sent}\"",
                                citation_loc,
                                doc.id,
                                f"tf_topic_true_{doc.id}_{t.lower()}"
                            )
                        else:
                            fake_terms = self._pick_distractors(t, vocab_pool, idx + len(tf_questions), 1, exclude_text=doc.content)
                            if fake_terms:
                                add_tf(
                                    f"True or False: \"{topic}\" primarily focuses on \"{fake_terms[0]}\" instead of \"{t}\".",
                                    1,
                                    f"False. {citation_loc} discusses \"{t}\": \"{clear_sent}\"",
                                    citation_loc,
                                    doc.id,
                                    f"tf_topic_false_{doc.id}_{t.lower()}"
                                )

        # --- ASSEMBLE SEPARATED SECTIONS (ALL MCQs FIRST, THEN ALL TRUE/FALSE) ---
        if q_mode == "mcq":
            combined = mcq_questions[:target_count]
            random.shuffle(combined)
        elif q_mode == "true_false":
            combined = tf_questions[:target_count]
            random.shuffle(combined)
        else:
            selected_mcq = mcq_questions[:mcq_goal]
            selected_tf = tf_questions[:tf_goal]
            remaining_needed = target_count - (len(selected_mcq) + len(selected_tf))
            if remaining_needed > 0:
                extra_mcq = mcq_questions[len(selected_mcq):len(selected_mcq) + remaining_needed]
                selected_mcq.extend(extra_mcq)
                remaining_needed = target_count - (len(selected_mcq) + len(selected_tf))
            if remaining_needed > 0:
                extra_tf = tf_questions[len(selected_tf):len(selected_tf) + remaining_needed]
                selected_tf.extend(extra_tf)
            random.shuffle(selected_mcq)
            random.shuffle(selected_tf)
            combined = selected_mcq + selected_tf

        for i, q in enumerate(combined, start=1):
            q.id = f"q_{i}"

        return combined[:target_count]

    def grade_quiz(self, questions: List[QuizQuestion], user_answers: Dict[str, int]) -> QuizResult:
        graded_list: List[GradedQuestion] = []
        correct_count = 0
        knowledge_gaps = []
        revision_pointers = []

        q_dict = {q.id: q for q in questions}

        for q_id, q in q_dict.items():
            user_choice = user_answers.get(q_id, -1)
            is_correct = (user_choice == q.correct_index)

            if is_correct:
                correct_count += 1
            else:
                knowledge_gaps.append(f"Difficulty with concept in: {q.source_citation}")
                revision_pointers.append(f"Review {q.source_citation}: {q.explanation}")

            graded_list.append(GradedQuestion(
                question_id=q_id,
                question=q.question,
                user_choice=user_choice,
                correct_choice=q.correct_index,
                is_correct=is_correct,
                explanation=q.explanation,
                source_citation=q.source_citation
            ))

        total = max(len(questions), 1)
        score_pct = round((correct_count / total) * 100, 1)

        if score_pct >= 90:
            letter = "A (Mastery)"
        elif score_pct >= 80:
            letter = "B (Proficient)"
        elif score_pct >= 70:
            letter = "C (Adequate)"
        elif score_pct >= 60:
            letter = "D (Needs Revision)"
        else:
            letter = "F (High Risk Gap)"

        return QuizResult(
            total_questions=total,
            score=correct_count,
            percentage=score_pct,
            grade_letter=letter,
            results=graded_list,
            knowledge_gaps=list(set(knowledge_gaps)),
            revision_pointers=revision_pointers[:4]
        )

    def generate_flashcards(self, max_cards: int = 6) -> List[Flashcard]:
        docs = self.doc_store.get_all()
        flashcards: List[Flashcard] = []

        for i, doc in enumerate(docs):
            if len(flashcards) >= max_cards:
                break

            sentences = self._extract_key_sentences(doc.content)
            if not sentences:
                continue

            lead = sentences[0]
            definition = lead
            takeaway = sentences[1] if len(sentences) > 1 else "Key principle to remember for exams."

            flashcards.append(Flashcard(
                id=f"card_{i+1}",
                term=doc.title,
                definition=definition,
                key_takeaway=takeaway,
                source_citation=f"From: {doc.title} ({doc.meta.get('source', 'Uploaded Notes')})"
            ))

        return flashcards

    def generate_study_summary(self) -> Dict[str, Any]:
        docs = self.doc_store.get_all()
        if not docs:
            return {"summary": "No documents uploaded yet.", "key_concepts": [], "exam_tips": []}

        key_concepts = []
        exam_tips = []

        for doc in docs[:5]:
            sentences = self._extract_key_sentences(doc.content)
            lead = sentences[0] if sentences else doc.content[:100]
            key_concepts.append({
                "concept": doc.title,
                "summary": lead,
                "citation": doc.meta.get("source", "Uploaded Document")
            })

        exam_tips.append("Make sure to distinguish between primary definitions and operational mechanisms.")
        exam_tips.append("Focus revision on sections flagged during test grading.")
        exam_tips.append("Review cited evidence paragraphs directly to verify conceptual boundaries.")

        return {
            "total_documents_analyzed": len(docs),
            "key_concepts": key_concepts,
            "exam_tips": exam_tips,
            "generated_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
