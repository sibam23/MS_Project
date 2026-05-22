"""
quiz_utils.py  –  Question-bank-driven adaptive quiz engine
============================================================

Supports enriched question_bank.json format:
  {
    "schema": { ... },   ← optional database schema metadata
    "questions": [ ... ] ← array of question objects
  }
  OR the legacy flat-array format: [ { ... }, ... ]

Flow
----
1.  load_question_bank()            – load questions + optional schema from JSON
2.  sample_quiz()                   – pick a stratified/filtered subset
3.  filter_questions_by_pdf()       – re-rank QB questions by relevance to PDF content
4.  generate_questions_from_pdfs()  – LLM generates new QB-format questions from PDFs
5.  evaluate_answers()              – semantic (LLM-based) grading
6.  generate_probes()               – one targeted follow-up per wrong answer
7.  evaluate_probes()               – grade probe answers
8.  generate_final_assessment()     – Markdown report: strengths / gaps / study plan
9.  tutor_answer()                  – free-chat fallback
"""

from __future__ import annotations

import json
import os
import random
import re
import textwrap
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MAX_CONTEXT_CHARS = 80_000
DEFAULT_BANK_PATH = Path(__file__).parent / "question_bank.json"


# ===========================================================================
# PDF helpers
# ===========================================================================

def extract_text(files) -> str:
    parts = []
    for f in files:
        try:
            fname = getattr(f, "name", "uploaded.pdf")
            doc = fitz.open(stream=f.read(), filetype="pdf")
            text = "\n".join(page.get_text() for page in doc).strip()
            if text:
                parts.append(f"=== FILE: {fname} ===\n\n{text}")
        except Exception:
            continue
    return "\n\n\n".join(parts)


def _build_context(text: str, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    text = (text or "").strip()
    if not text or len(text) <= max_chars:
        return text
    lines = text.splitlines(keepends=True)
    blocks: list[tuple[str, str]] = []
    header, body_lines = None, []
    for line in lines:
        if line.startswith("=== FILE:"):
            if header is not None:
                blocks.append((header, "".join(body_lines)))
            header, body_lines = line, []
        else:
            body_lines.append(line)
    if header is not None:
        blocks.append((header, "".join(body_lines)))
    if not blocks:
        return text[:max_chars]
    per_block = max_chars // len(blocks)
    return "\n\n".join(h + b[:per_block] for h, b in blocks)


# ===========================================================================
# Question-bank loading
# ===========================================================================

def load_question_bank(path: str | Path = DEFAULT_BANK_PATH) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Load questions from a JSON file.

    Returns
    -------
    (questions, schema)
        questions : list of question dicts
        schema    : schema dict (may be empty {} if not present)

    Supports both formats:
      • Enriched: { "schema": {...}, "questions": [...] }
      • Legacy:   [ {...}, {...}, ... ]
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Question bank not found at {p.resolve()}")
    with p.open(encoding="utf-8") as fh:
        raw = json.load(fh)

    if isinstance(raw, list):
        return raw, {}
    elif isinstance(raw, dict):
        questions = raw.get("questions", [])
        schema = raw.get("schema", {})
        if not isinstance(questions, list):
            raise ValueError("'questions' key must be a JSON array.")
        return questions, schema
    else:
        raise ValueError("question_bank.json must be a JSON object or array.")


# ===========================================================================
# Schema context builder
# ===========================================================================

def schema_to_context_string(schema: dict[str, Any]) -> str:
    """
    Convert the schema dict to a compact text block suitable for LLM context.
    """
    if not schema:
        return ""

    lines = [f"DATABASE: {schema.get('database_name', 'Unknown')}",
             schema.get('description', ''), ""]

    for tname, tdef in schema.get("tables", {}).items():
        lines.append(f"TABLE: {tname}  -- {tdef.get('description','')}")
        for col in tdef.get("columns", []):
            notes = f"  [{col.get('notes','')}]" if col.get("notes") else ""
            constraints = col.get("constraints", "")
            lines.append(f"  {col['name']}  {col['type']}  {constraints}{notes}")
        lines.append("")

    lines.append("FOREIGN KEY RELATIONSHIPS:")
    for rel in schema.get("relationships", []):
        lines.append(f"  {rel['from']}  →  {rel['to']}  ({rel['type']})")

    return "\n".join(lines)


# ===========================================================================
# Quiz sampling
# ===========================================================================

def sample_quiz(
    bank: list[dict[str, Any]],
    n: int = 5,
    section_filter: str | None = None,
    topic_hint: str | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """
    Pick n questions from the bank using stratified or filtered sampling.
    """
    rng = random.Random(seed)
    pool = list(bank)

    if section_filter:
        filtered = [q for q in pool if q.get("section", "").lower() == section_filter.lower()]
        if len(filtered) >= n:
            pool = filtered

    if topic_hint:
        hint_lower = topic_hint.lower()
        def _matches(q):
            haystack = " ".join([
                q.get("question", ""),
                q.get("topic", ""),
                " ".join(q.get("concepts", [])),
            ]).lower()
            return hint_lower in haystack

        hinted = [q for q in pool if _matches(q)]
        if len(hinted) >= n:
            pool = hinted
        elif hinted:
            others = [q for q in pool if not _matches(q)]
            rng.shuffle(others)
            pool = hinted + others

    if not section_filter and not topic_hint:
        buckets: dict[str, list] = {}
        for q in pool:
            s = q.get("section", "Other")
            buckets.setdefault(s, []).append(q)
        selected: list[dict] = []
        tier_names = list(buckets.keys())
        rng.shuffle(tier_names)
        idx = 0
        while len(selected) < n and any(buckets[t] for t in tier_names):
            tier = tier_names[idx % len(tier_names)]
            if buckets[tier]:
                item = rng.choice(buckets[tier])
                buckets[tier].remove(item)
                selected.append(item)
            idx += 1
        return selected

    rng.shuffle(pool)
    return pool[:n]


# ===========================================================================
# PDF-aware quiz sourcing  (NEW)
# ===========================================================================

def filter_questions_by_pdf(
    bank: list[dict[str, Any]],
    pdf_context: str,
    n: int = 5,
    section_filter: str | None = None,
    topic_hint: str | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """
    Re-rank and filter QB questions by relevance to the uploaded PDF content,
    then return the top-n most relevant ones.

    The LLM scores each question 0-10 for relevance to the PDF material, and
    we pick from the highest-scoring questions (still respecting section_filter
    and topic_hint if provided).

    Falls back to regular sample_quiz() if scoring fails or PDF is empty.
    """
    if not pdf_context or not bank:
        return sample_quiz(bank, n=n, section_filter=section_filter,
                           topic_hint=topic_hint, seed=seed)

    # Pre-filter by section/topic before scoring (keeps prompt size manageable)
    pool = list(bank)
    if section_filter:
        filtered = [q for q in pool if q.get("section", "").lower() == section_filter.lower()]
        if filtered:
            pool = filtered
    if topic_hint:
        hint_lower = topic_hint.lower()
        hinted = [q for q in pool if hint_lower in " ".join([
            q.get("question", ""), q.get("topic", ""),
            " ".join(q.get("concepts", []))
        ]).lower()]
        if hinted:
            pool = hinted

    # Cap at 60 questions to keep prompt size sane
    rng = random.Random(seed)
    sample_pool = pool if len(pool) <= 60 else rng.sample(pool, 60)

    pdf_excerpt = _build_context(pdf_context, max_chars=6_000)

    questions_json = json.dumps([
        {
            "idx": i,
            "question": q.get("question", ""),
            "topic": q.get("topic", ""),
            "concepts": q.get("concepts", []),
            "section": q.get("section", ""),
        }
        for i, q in enumerate(sample_pool)
    ], ensure_ascii=False)

    prompt = textwrap.dedent(f"""
        You are helping select quiz questions that are most relevant to a student's
        course material (slides/worksheets).

        COURSE MATERIAL EXCERPT:
        \"\"\"
        {pdf_excerpt}
        \"\"\"

        Score each question below from 0 to 10 based on how directly relevant it is
        to the topics, concepts, and SQL patterns covered in the course material above.
        10 = directly covered, 5 = partially related, 0 = unrelated.

        Return ONLY a JSON array (no markdown, no prose):
        [
          {{"idx": <same idx>, "relevance": <0-10>}},
          ...
        ]

        QUESTIONS:
        {questions_json}
    """)

    try:
        raw = _chat(prompt, temperature=0.1)
        scores = _safe_json(raw)
        score_map = {s["idx"]: s["relevance"] for s in scores}
    except Exception:
        # Fallback: regular sampling
        return sample_quiz(bank, n=n, section_filter=section_filter,
                           topic_hint=topic_hint, seed=seed)

    # Sort by relevance descending, pick top-n (with stratification if no filter)
    scored_pool = sorted(
        [(score_map.get(i, 0), q) for i, q in enumerate(sample_pool)],
        key=lambda x: x[0],
        reverse=True,
    )

    if section_filter or topic_hint:
        # Simple top-n
        return [q for _, q in scored_pool[:n]]
    else:
        # Stratified: pick top questions but balance across difficulty tiers
        # Group top candidates by section
        tier_buckets: dict[str, list] = {}
        for score, q in scored_pool:
            s = q.get("section", "Other")
            tier_buckets.setdefault(s, []).append((score, q))

        selected = []
        tier_names = list(tier_buckets.keys())
        idx = 0
        while len(selected) < n and any(tier_buckets[t] for t in tier_names):
            tier = tier_names[idx % len(tier_names)]
            if tier_buckets[tier]:
                selected.append(tier_buckets[tier].pop(0)[1])
            idx += 1
        return selected


def generate_questions_from_pdfs(
    pdf_context: str,
    bank: list[dict[str, Any]],
    schema: dict[str, Any] | None = None,
    n: int = 5,
    section_filter: str | None = None,
    topic_hint: str | None = None,
) -> list[dict[str, Any]]:
    """
    Generate n new quiz questions grounded in the PDF content, using the
    existing question bank only as a format/difficulty/style reference.

    Returns a list of question dicts in the same format as QB questions:
        question, answer_ref, section, topic, concepts, tables_used, id
    """
    if not pdf_context:
        raise ValueError("No PDF content available to generate questions from.")

    pdf_excerpt = _build_context(pdf_context, max_chars=12_000)
    schema_block = (
        f"\nDATABASE SCHEMA (questions must use these tables/columns):\n"
        f"{schema_to_context_string(schema)}\n"
    ) if schema else ""

    # Pick a few QB examples to demonstrate the expected output format
    example_pool = list(bank)
    if section_filter:
        tier_examples = [q for q in example_pool if q.get("section", "").lower() == section_filter.lower()]
        if tier_examples:
            example_pool = tier_examples
    examples = random.sample(example_pool, min(4, len(example_pool)))
    examples_json = json.dumps([
        {
            "question":   e.get("question", ""),
            "answer_ref": e.get("answer_ref", ""),
            "section":    e.get("section", ""),
            "topic":      e.get("topic", ""),
            "concepts":   e.get("concepts", []),
            "tables_used": e.get("tables_used", []),
        }
        for e in examples
    ], ensure_ascii=False, indent=2)

    section_instruction = (
        f'All generated questions must have "section": "{section_filter}".'
        if section_filter else
        f'Distribute the {n} questions across difficulty tiers: Easy, Medium, Hard.'
    )
    topic_instruction = (
        f'Focus questions on the topic: "{topic_hint}".'
        if topic_hint else
        "Cover a variety of SQL concepts present in the course material."
    )

    prompt = textwrap.dedent(f"""
        You are an expert SQL instructor creating quiz questions for students.
        {schema_block}
        COURSE MATERIAL (slides / worksheets — questions must be grounded in this):
        \"\"\"
        {pdf_excerpt}
        \"\"\"

        STYLE REFERENCE — existing question bank examples (use these only as a guide
        for approximate difficulty level and question style, not as a strict template):
        {examples_json}

        Task: Generate exactly {n} SQL quiz questions based on the course material above.

        Requirements:
        - {section_instruction}
        - {topic_instruction}
        - Each question must be answerable using the SQL concepts taught in the material.
        - "answer_ref" must be a correct, concise SQL query or short answer.
        - "concepts" should list the specific SQL features tested (e.g. ["GROUP BY", "HAVING"]).
        - "tables_used" must list only tables that exist in the provided schema (if any).
        - Match the approximate difficulty level of the examples, but feel free to vary
          phrasing, question structure, and focus based on what the PDF material covers.
        - Do NOT copy questions verbatim from the examples — generate new ones from the PDF.

        Return ONLY a JSON array (no markdown fences, no prose):
        [
          {{
            "question":    "<the question text>",
            "answer_ref":  "<correct SQL or short answer>",
            "section":     "<Easy | Medium | Hard>",
            "topic":       "<short topic label>",
            "concepts":    ["<concept1>", ...],
            "tables_used": ["<table1>", ...]
          }},
          ...
        ]
    """)

    raw = _chat(prompt, temperature=0.5)
    generated = _safe_json(raw)

    if not isinstance(generated, list):
        raise ValueError("LLM did not return a JSON array of questions.")

    # Normalise and tag as generated
    result = []
    for i, q in enumerate(generated[:n]):
        result.append({
            "id":          f"gen_{i}",
            "question":    q.get("question", ""),
            "answer_ref":  q.get("answer_ref", ""),
            "section":     q.get("section", section_filter or "Medium"),
            "topic":       q.get("topic", topic_hint or ""),
            "concepts":    q.get("concepts", []),
            "tables_used": q.get("tables_used", []),
            "_generated":  True,   # internal flag so UI can badge them
        })
    return result


# ===========================================================================
# LLM helpers
# ===========================================================================

def _chat(prompt: str, temperature: float = 0.3) -> str:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def _safe_json(raw: str) -> Any:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = cleaned[: cleaned.rfind("```")].strip() if "```" in cleaned else cleaned
    if not (cleaned.startswith("[") or cleaned.startswith("{")):
        starts = [cleaned.find("["), cleaned.find("{")]
        starts = [i for i in starts if i != -1]
        ends_r = [cleaned.rfind("]"), cleaned.rfind("}")]
        end = max(ends_r) if any(e != -1 for e in ends_r) else -1
        if starts and end != -1:
            cleaned = cleaned[min(starts): end + 1]
    data = json.loads(cleaned)
    if isinstance(data, dict) and "questions" in data:
        return data["questions"]
    return data


# ===========================================================================
# Core pipeline
# ===========================================================================

def evaluate_answers(
    questions: list[dict[str, Any]],
    student_answers: list[str],
    pdf_context: str = "",
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Semantically grade answers against answer_ref using LLM in a single batch call.
    """
    if not questions or not student_answers:
        return {"correct": 0, "total": 0, "score_pct": 0.0, "results": [], "wrong_items": []}

    pairs = list(zip(questions, student_answers))
    total = len(pairs)

    schema_block = (
        f"\nDATABASE SCHEMA (use this to understand table/column names):\n"
        f"{schema_to_context_string(schema)}\n"
    ) if schema else ""

    context_block = (
        f"\nCOURSE MATERIAL:\n\"\"\"\n{_build_context(pdf_context)[:20_000]}\n\"\"\"\n"
        if pdf_context else ""
    )

    pairs_json = json.dumps([
        {
            "idx": i,
            "question": q.get("question", ""),
            "correct_answer": q.get("answer_ref", ""),
            "student_answer": str(a or "").strip(),
            "topic": q.get("topic", ""),
            "concepts": q.get("concepts", []),
        }
        for i, (q, a) in enumerate(pairs)
    ], ensure_ascii=False)

    prompt = textwrap.dedent(f"""
        You are a strict but fair SQL quiz grader.
        {schema_block}{context_block}
        A SQL answer is correct if it would produce the same result as the reference.
        Accept: equivalent syntax (BETWEEN vs >= AND <=), different alias names,
        extra/fewer spaces, column order differences where not specified, minor
        capitalisation differences.
        Reject: wrong table, wrong column, missing JOIN, wrong aggregate, wrong filter.

        Return ONLY a JSON array (no markdown, no prose):
        [
          {{
            "idx": <same idx>,
            "is_correct": true | false,
            "brief_feedback": "<one sentence: why correct, or what key error was made>"
          }},
          ...
        ]

        ITEMS:
        {pairs_json}
    """)

    raw = _chat(prompt, temperature=0.1)
    try:
        grades = _safe_json(raw)
        grade_map = {g["idx"]: g for g in grades}
    except Exception:
        grade_map = {i: {"is_correct": False, "brief_feedback": "Grading failed."} for i in range(total)}

    results = []
    correct = 0
    for i, (q, a) in enumerate(pairs):
        grade = grade_map.get(i, {"is_correct": False, "brief_feedback": ""})
        is_correct = bool(grade.get("is_correct", False))
        if is_correct:
            correct += 1
        results.append({
            "question_id":    q.get("id", i),
            "question":       q.get("question", ""),
            "section":        q.get("section", ""),
            "topic":          q.get("topic", ""),
            "concepts":       q.get("concepts", []),
            "tables_used":    q.get("tables_used", []),
            "student_answer": str(a or "").strip(),
            "correct_answer": q.get("answer_ref", ""),
            "is_correct":     is_correct,
            "brief_feedback": grade.get("brief_feedback", ""),
        })

    wrong_items = [r for r in results if not r["is_correct"]]
    return {
        "correct":    correct,
        "total":      total,
        "score_pct":  round(correct / total * 100, 1) if total else 0.0,
        "results":    results,
        "wrong_items": wrong_items,
    }


def generate_probes(
    wrong_items: list[dict[str, Any]],
    pdf_context: str = "",
    schema: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    For each wrong answer, generate ONE targeted probe question.
    """
    if not wrong_items:
        return []

    schema_block = (
        f"\nDATABASE SCHEMA:\n{schema_to_context_string(schema)}\n"
    ) if schema else ""

    items_json = json.dumps([
        {
            "idx":             i,
            "question":        w["question"],
            "correct_answer":  w["correct_answer"],
            "student_answer":  w["student_answer"],
            "topic":           w.get("topic", ""),
            "concepts":        w.get("concepts", []),
            "brief_feedback":  w.get("brief_feedback", ""),
        }
        for i, w in enumerate(wrong_items)
    ], ensure_ascii=False)

    prompt = textwrap.dedent(f"""
        You are an adaptive SQL tutor.
        {schema_block}
        A student got the following questions WRONG. For each one, craft exactly
        ONE targeted probe question that tests the specific SQL concept they likely
        misunderstood — do NOT just rephrase the original question. Make it simpler
        and more focused on the exact weak point identified in brief_feedback.

        Return ONLY a JSON array (no markdown, no prose):
        [
          {{
            "idx":              <same idx>,
            "probe_question":   "<focused follow-up question>",
            "probe_answer_ref": "<correct short SQL snippet or 1-sentence answer>",
            "concept_tag":      "<3-6 word concept label>"
          }},
          ...
        ]

        WRONG ITEMS:
        {items_json}
    """)

    raw = _chat(prompt, temperature=0.35)
    try:
        probes_raw = _safe_json(raw)
        probe_map = {p["idx"]: p for p in probes_raw}
    except Exception:
        probe_map = {}

    probes = []
    for i, w in enumerate(wrong_items):
        p = probe_map.get(i, {})
        probes.append({
            "source_question_id": w.get("question_id"),
            "source_question":    w["question"],
            "correct_answer":     w["correct_answer"],
            "student_answer":     w["student_answer"],
            "topic":              w.get("topic", ""),
            "concepts":           w.get("concepts", []),
            "tables_used":        w.get("tables_used", []),
            "probe_question":     p.get("probe_question", "Can you explain your reasoning?"),
            "probe_answer_ref":   p.get("probe_answer_ref", ""),
            "concept_tag":        p.get("concept_tag", "general"),
        })
    return probes


def evaluate_probes(
    probes: list[dict[str, Any]],
    probe_answers: list[str],
    pdf_context: str = "",
    schema: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Grade student answers to probe questions.
    """
    if not probes or not probe_answers:
        return probes

    schema_block = (
        f"\nDATABASE SCHEMA:\n{schema_to_context_string(schema)}\n"
    ) if schema else ""

    pairs_json = json.dumps([
        {
            "idx":              i,
            "concept_tag":      p["concept_tag"],
            "probe_question":   p["probe_question"],
            "probe_answer_ref": p["probe_answer_ref"],
            "student_answer":   str(probe_answers[i] if i < len(probe_answers) else "").strip(),
        }
        for i, p in enumerate(probes)
    ], ensure_ascii=False)

    prompt = textwrap.dedent(f"""
        Grade these SQL probe answers. Accept equivalent SQL syntax.
        {schema_block}
        Return ONLY a JSON array:
        [
          {{
            "idx":            <same idx>,
            "is_correct":     true | false,
            "probe_feedback": "<1-2 sentences explaining the correct concept>"
          }},
          ...
        ]

        PAIRS:
        {pairs_json}
    """)

    raw = _chat(prompt, temperature=0.2)
    try:
        grades = _safe_json(raw)
        grade_map = {g["idx"]: g for g in grades}
    except Exception:
        grade_map = {}

    enriched = []
    for i, p in enumerate(probes):
        g = grade_map.get(i, {"is_correct": False, "probe_feedback": ""})
        enriched.append({
            **p,
            "probe_student_answer": str(probe_answers[i] if i < len(probe_answers) else "").strip(),
            "probe_is_correct":     bool(g.get("is_correct", False)),
            "probe_feedback":       g.get("probe_feedback", ""),
        })
    return enriched


def generate_final_assessment(
    eval_result: dict[str, Any],
    graded_probes: list[dict[str, Any]],
    pdf_context: str = "",
    schema: dict[str, Any] | None = None,
) -> str:
    """
    Write a holistic Markdown assessment.
    """
    schema_block = (
        f"\nDATABASE SCHEMA:\n{schema_to_context_string(schema)}\n"
    ) if schema else ""

    correct_list = [
        f"- [{r.get('topic','')}] {r['question']}"
        for r in eval_result.get("results", []) if r["is_correct"]
    ]
    wrong_list = [
        f"- [{r.get('topic','')}] {r['question']}  ← {r.get('brief_feedback','')}"
        for r in eval_result.get("wrong_items", [])
    ]
    probe_list = [
        (
            f"- Concept: {p['concept_tag']}  |  "
            f"probe: {p['probe_question']}  |  "
            f"still_wrong={not p['probe_is_correct']}  |  "
            f"feedback: {p['probe_feedback']}"
        )
        for p in graded_probes
    ]

    prompt = textwrap.dedent(f"""
        You are a knowledgeable, encouraging SQL tutor writing a personalised report.
        {schema_block}

        === QUIZ RESULTS ===
        Score: {eval_result['correct']}/{eval_result['total']} ({eval_result['score_pct']}%)

        CORRECT:
        {chr(10).join(correct_list) or "None"}

        WRONG:
        {chr(10).join(wrong_list) or "None"}

        PROBE RESULTS:
        {chr(10).join(probe_list) or "No probes (all correct)"}

        Write a concise Markdown report with EXACTLY these sections:

        ## Score Summary
        ## Strengths
        ## Gaps to Address
        ## Personalised Study Plan

        Rules:
        - Name specific SQL concepts (e.g. "HAVING clause", "LAG window function").
        - Mark gaps where the student ALSO failed the probe as "needs deeper review".
        - Study plan: 3-5 concrete actions (re-read, practice query type, etc.).
        - 3-6 bullets per section; no long paragraphs.
        - Tone: encouraging and direct.
    """)

    return _chat(prompt, temperature=0.45)


# ===========================================================================
# Free-chat tutor
# ===========================================================================

def tutor_answer(
    pdf_text: str,
    user_message: str,
    last_feedback: str | None = None,
    schema: dict[str, Any] | None = None,
) -> str:
    context = _build_context(pdf_text or "", MAX_CONTEXT_CHARS)
    schema_block = (
        f"\nDATABASE SCHEMA:\n{schema_to_context_string(schema)}\n"
    ) if schema else ""

    prompt = textwrap.dedent(f"""
        You are a helpful, friendly SQL tutor.
        {schema_block}
        COURSE MATERIAL:
        \"\"\"{context}\"\"\"

        PREVIOUS FEEDBACK:
        \"\"\"{last_feedback or ""}\"\"\"

        Student message:
        \"\"\"{user_message}\"\"\"

        Respond clearly and concisely. Reference specific SQL concepts and table
        names from the schema where relevant. If they ask to generate questions,
        tell them to use the quiz interface instead.
    """)
    return _chat(prompt, temperature=0.5)
