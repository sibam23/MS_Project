"""
app.py  –  Adaptive SQL Quiz Tutor  (question-bank + schema diagram edition)
=============================================================================

Stages
------
  idle      → no quiz active; schema diagram shown in sidebar
  quiz      → questions displayed, awaiting submission
  probing   → follow-up probe questions for wrong answers
  assessed  → final assessment shown
"""

import re
import json
import streamlit as st
from pathlib import Path

from quiz_utils import (
    load_question_bank,
    sample_quiz,
    filter_questions_by_pdf,
    generate_questions_from_pdfs,
    evaluate_answers,
    generate_probes,
    evaluate_probes,
    generate_final_assessment,
    tutor_answer,
    extract_text,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="SQL Adaptive Quiz Tutor", layout="wide")

# ---------------------------------------------------------------------------
# Schema diagram renderer  (pure HTML/CSS, renders inside st.sidebar)
# ---------------------------------------------------------------------------

def _render_schema_diagram(schema: dict) -> str:
    """
    Build an HTML string that renders a clean, readable ER-style schema card
    for each table, with FK arrows described as a legend.
    Designed to fit in the Streamlit sidebar.
    """
    if not schema or not schema.get("tables"):
        return ""

    TABLE_COLORS = {
        "patients":       ("#1a73e8", "#e8f0fe"),
        "admissions":     ("#0f9d58", "#e6f4ea"),
        "doctors":        ("#e37400", "#fef3e2"),
        "province_names": ("#a142f4", "#f3e8fd"),
    }
    DEFAULT_COLOR = ("#5f6368", "#f1f3f4")

    cards_html = ""
    for tname, tdef in schema["tables"].items():
        accent, bg = TABLE_COLORS.get(tname, DEFAULT_COLOR)
        cols_rows = ""
        for col in tdef.get("columns", []):
            is_pk  = "PRIMARY KEY" in col.get("constraints", "")
            is_fk  = "FOREIGN KEY" in col.get("constraints", "")
            badge  = ""
            if is_pk:
                badge = f'<span style="background:{accent};color:#fff;border-radius:3px;padding:0 4px;font-size:10px;margin-right:4px;">PK</span>'
            elif is_fk:
                badge = f'<span style="background:#ea4335;color:#fff;border-radius:3px;padding:0 4px;font-size:10px;margin-right:4px;">FK</span>'
            nullable = "✦ " if "NULLABLE" in col.get("constraints", "") else ""
            note = f'<span style="color:#888;font-size:10px;"> — {col["notes"]}</span>' if col.get("notes") else ""
            cols_rows += f"""
            <tr>
              <td style="padding:3px 6px;font-family:monospace;font-size:12px;">
                {badge}{nullable}<b>{col['name']}</b>
              </td>
              <td style="padding:3px 6px;font-size:11px;color:#555;">
                {col['type']}{note}
              </td>
            </tr>"""

        cards_html += f"""
        <div style="
            border:1px solid {accent};
            border-radius:8px;
            margin-bottom:12px;
            overflow:hidden;
            box-shadow:0 1px 3px rgba(0,0,0,.12);
        ">
          <div style="
              background:{accent};
              color:#fff;
              padding:6px 10px;
              font-weight:700;
              font-size:13px;
              letter-spacing:.4px;
          ">  {tname.upper()}</div>
          <div style="background:{bg};padding:4px 0;">
            <table style="width:100%;border-collapse:collapse;">
              {cols_rows}
            </table>
          </div>
          <div style="background:#fff;padding:4px 10px;font-size:11px;color:#666;font-style:italic;">
            {tdef.get('description','')}
          </div>
        </div>"""

    # Relationships legend
    rels_html = ""
    for rel in schema.get("relationships", []):
        arrow_color = "#ea4335" if "MANY" in rel["type"] else "#1a73e8"
        rels_html += f"""
        <div style="font-size:11px;margin:3px 0;font-family:monospace;">
          <span style="color:{arrow_color};font-weight:bold;">
            {rel['from']}
          </span>
          &nbsp;→&nbsp;
          <span style="color:#1a73e8;">{rel['to']}</span>
          <span style="color:#888;"> ({rel['type']})</span>
        </div>"""

    html = f"""
    <div style="font-family:sans-serif;">
      <h4 style="margin:0 0 10px 0;color:#202124;">
        {schema.get('database_name','Database Schema')}
      </h4>
      <p style="font-size:11px;color:#555;margin:0 0 12px 0;">
        {schema.get('description','')}
      </p>
      {cards_html}
      <details style="margin-top:4px;">
        <summary style="cursor:pointer;font-size:12px;font-weight:600;color:#444;">
          Relationships
        </summary>
        <div style="margin-top:6px;padding-left:4px;">{rels_html}</div>
      </details>
    </div>
    """
    return html


# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------

_DEFAULTS: dict = {
    "stage": "idle",
    "pdf_text": "",
    "bank": [],
    "schema": {},
    "questions": [],
    "student_answers": [],
    "eval_result": {},
    "probes": [],
    "probe_answers": [],
    "graded_probes": [],
    "final_report": "",
    "quiz_source_mode": "filter_by_pdf",  # "standard" | "filter_by_pdf" | "generate_from_pdf"
    "chat_history": [
        {
            "role": "assistant",
            "content": (
                "Welcome to the SQL Adaptive Quiz Tutor.\n\n"
                "Upload **question_bank.json** in the sidebar and click **Load Question Bank**.\n\n"
                "Then try:\n"
                "- `start a quiz`\n"
                "- `give me 5 easy questions`\n"
                "- `quiz me on SQL JOINs`\n"
                "- `give me 3 hard questions on window functions`"
            ),
        }
    ],
}

for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Question Bank")
    bank_file = st.file_uploader("Upload question_bank.json", type="json", key="bank_upload")
    if st.button("Load Question Bank"):
        if bank_file:
            try:
                raw = json.load(bank_file)
                qs, schema = (raw, {}) if isinstance(raw, list) else (raw.get("questions", []), raw.get("schema", {}))
                st.session_state.bank   = qs
                st.session_state.schema = schema
                st.success(f"Loaded {len(qs)} questions")
            except Exception as e:
                st.error(f"Failed: {e}")
        else:
            try:
                default_path = Path(__file__).parent / "question_bank.json"
                qs, schema = load_question_bank(default_path)
                st.session_state.bank   = qs
                st.session_state.schema = schema
                st.success(f"Loaded {len(qs)} questions from default bank")
            except FileNotFoundError:
                st.error("No question_bank.json found. Please upload one.")

    st.divider()
    st.header("Course PDFs (optional)")
    uploaded_files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True, key="pdf_upload")
    if st.button("Load PDFs"):
        if uploaded_files:
            st.session_state.pdf_text = extract_text(uploaded_files)
            st.success("PDFs loaded")
        else:
            st.warning("No files selected.")

    st.divider()
    if st.button("Reset Quiz"):
        for k, v in _DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()

    # Quiz source mode — only shown when PDFs have been loaded
    if st.session_state.pdf_text:
        st.divider()
        st.markdown("**Quiz Source Mode**")
        _MODE_LABELS = {
            "standard":          "Standard (Question Bank only)",
            "filter_by_pdf":     "Filter QB by PDF relevance",
            "generate_from_pdf": "Generate new questions from PDFs",
        }
        current_mode = st.session_state.get("quiz_source_mode", "standard")
        selected_label = st.radio(
            "How should questions be sourced?",
            options=list(_MODE_LABELS.values()),
            index=list(_MODE_LABELS.keys()).index(current_mode),
            key="mode_radio",
            label_visibility="collapsed",
        )
        new_mode = {v: k for k, v in _MODE_LABELS.items()}[selected_label]
        if new_mode != st.session_state.quiz_source_mode:
            st.session_state.quiz_source_mode = new_mode

        if new_mode == "filter_by_pdf":
            st.caption(
                "The LLM scores every QB question for relevance to your PDFs "
                "and selects the most aligned ones."
            )
        elif new_mode == "generate_from_pdf":
            st.caption(
                "The LLM writes brand-new questions grounded in your PDF content, "
                "using the QB as a style and difficulty guide."
            )

    # Schema diagram (always shown when schema is loaded)
    if st.session_state.schema:
        st.divider()
        diagram_html = _render_schema_diagram(st.session_state.schema)
        if diagram_html:
            st.markdown("**Database Schema**")
            st.components.v1.html(diagram_html, height=900, scrolling=True)

# ---------------------------------------------------------------------------
# Main area title
# ---------------------------------------------------------------------------

st.title("SQL Adaptive Quiz Tutor")
st.markdown(
    "Load your **question_bank.json** in the sidebar, then ask me to start a quiz. "
    "The schema diagram for the database lives in the sidebar for easy reference."
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _infer_quiz_params(msg: str) -> tuple[int, str | None, str | None]:
    lower = msg.lower()
    m = re.search(r"(\d+)", lower)
    n = max(1, min(int(m.group(1)), 20)) if m else 5
    section = next((s.capitalize() for s in ("easy", "medium", "hard") if s in lower), None)
    tm = re.search(r"(?:on|about|for)\s+(.+)", lower)
    topic = tm.group(1).strip(" .!?,") if tm else None
    return n, section, topic


def _wants_quiz(msg: str) -> bool:
    lower = msg.lower()
    has_verb  = any(w in lower for w in ("generate", "give", "start", "make", "create", "quiz me"))
    has_noun  = any(w in lower for w in ("quiz", "question", "questions", "test"))
    return has_verb and has_noun or lower.strip() in ("start", "start quiz", "quiz me")


# ---------------------------------------------------------------------------
# Chat area
# ---------------------------------------------------------------------------

st.subheader("Chat")
for msg in st.session_state.chat_history:
    with st.chat_message("assistant" if msg["role"] == "assistant" else "user"):
        st.markdown(msg["content"])

user_msg = st.chat_input(
    "Try: 'give me 5 easy questions', 'quiz me on JOINs', or ask anything SQL-related…"
)

if user_msg:
    st.session_state.chat_history.append({"role": "user", "content": user_msg})

    if _wants_quiz(user_msg):
        if not st.session_state.bank:
            reply = "No question bank loaded. Upload **question_bank.json** in the sidebar first."
        else:
            n, section, topic = _infer_quiz_params(user_msg)
            mode = st.session_state.get("quiz_source_mode", "standard")
            try:
                if mode == "generate_from_pdf":
                    if not st.session_state.pdf_text:
                        reply = "No PDFs loaded. Upload course PDFs in the sidebar first, or switch to Standard mode."
                        st.session_state.chat_history.append({"role": "assistant", "content": reply})
                        st.rerun()
                    with st.spinner("Generating questions from your course PDFs…"):
                        qs = generate_questions_from_pdfs(
                            st.session_state.pdf_text,
                            st.session_state.bank,
                            schema=st.session_state.schema or None,
                            n=n,
                            section_filter=section,
                            topic_hint=topic,
                        )
                    source_note = "generated from your course PDFs"
                elif mode == "filter_by_pdf":
                    if not st.session_state.pdf_text:
                        reply = "No PDFs loaded. Upload course PDFs in the sidebar first, or switch to Standard mode."
                        st.session_state.chat_history.append({"role": "assistant", "content": reply})
                        st.rerun()
                    with st.spinner("Selecting the most relevant questions from the Question Bank…"):
                        qs = filter_questions_by_pdf(
                            st.session_state.bank,
                            st.session_state.pdf_text,
                            n=n,
                            section_filter=section,
                            topic_hint=topic,
                        )
                    source_note = "filtered from the Question Bank by PDF relevance"
                else:
                    qs = sample_quiz(st.session_state.bank, n=n, section_filter=section, topic_hint=topic)
                    source_note = "from the Question Bank"

                st.session_state.questions       = qs
                st.session_state.student_answers = [""] * len(qs)
                st.session_state.stage           = "quiz"
                st.session_state.eval_result     = {}
                st.session_state.probes          = []
                st.session_state.probe_answers   = []
                st.session_state.graded_probes   = []
                st.session_state.final_report    = ""

                desc = f"{len(qs)} question{'s' if len(qs) != 1 else ''}"
                if section: desc += f" ({section})"
                if topic:   desc += f" on **{topic}**"
                reply = (
                    f"Here's your quiz — {desc} {source_note}. "
                    "The schema diagram in the sidebar will help you identify tables and columns. "
                    "Answer below and click **Submit Answers**."
                )
            except Exception as e:
                reply = f"Sorry, couldn't generate the quiz: `{e}`"
    else:
        reply = tutor_answer(
            st.session_state.pdf_text,
            user_msg,
            st.session_state.final_report or None,
            schema=st.session_state.schema or None,
        )

    st.session_state.chat_history.append({"role": "assistant", "content": reply})
    st.rerun()


# ---------------------------------------------------------------------------
# Concept badge helper
# ---------------------------------------------------------------------------

def _concept_pills(concepts: list[str], tables: list[str]) -> str:
    pill_style = (
        "display:inline-block;background:#e8f0fe;color:#1a73e8;"
        "border-radius:12px;padding:2px 8px;font-size:11px;margin:2px;"
    )
    tbl_style = (
        "display:inline-block;background:#e6f4ea;color:#0f9d58;"
        "border-radius:12px;padding:2px 8px;font-size:11px;margin:2px;"
    )
    pills = "".join(f'<span style="{pill_style}">{c}</span>' for c in concepts)
    tbls  = "".join(f'<span style="{tbl_style}">{t}</span>' for t in tables)
    return pills + tbls


# ---------------------------------------------------------------------------
# STAGE: QUIZ
# ---------------------------------------------------------------------------

if st.session_state.stage == "quiz" and st.session_state.questions:
    st.divider()
    st.subheader("Quiz")

    if st.session_state.schema:
        st.info("The **database schema diagram** is in the sidebar — expand it to see table structures and column names.")

    current_answers: list[str] = []
    for i, q in enumerate(st.session_state.questions):
        section_badge = q.get("section", "")
        topic_text    = q.get("topic", "")
        concepts      = q.get("concepts", [])
        tables_used   = q.get("tables_used", [])

        col1, col2 = st.columns([6, 1])
        with col1:
            generated_badge = (
                "<span style='background:#fce8ff;color:#8b00d4;border-radius:4px;"
                "padding:2px 6px;font-size:10px;margin-right:6px;'>PDF-generated</span>"
                if q.get("_generated") else ""
            )
            st.markdown(
                f"**Q{i+1}.** "
                f"<span style='background:#f1f3f4;border-radius:4px;padding:2px 6px;"
                f"font-size:11px;color:#555;margin-right:6px;'>{section_badge}</span>"
                f"{generated_badge}"
                f"{q.get('question','')}",
                unsafe_allow_html=True,
            )
        with col2:
            if topic_text:
                st.caption(f"{topic_text}")

        if concepts or tables_used:
            st.markdown(
                _concept_pills(concepts, tables_used),
                unsafe_allow_html=True,
            )

        val = st.text_area(
            "Your SQL answer:",
            value=st.session_state.student_answers[i],
            key=f"qa_{i}",
            height=90,
            placeholder="SELECT ...",
        )
        current_answers.append(val)
        st.markdown("---")

    if st.button("Submit Answers", type="primary"):
        st.session_state.student_answers = current_answers
        with st.spinner("Grading your answers…"):
            result = evaluate_answers(
                st.session_state.questions,
                current_answers,
                st.session_state.pdf_text,
                schema=st.session_state.schema or None,
            )
        st.session_state.eval_result = result

        if result["wrong_items"]:
            with st.spinner("Preparing follow-up probe questions…"):
                probes = generate_probes(
                    result["wrong_items"],
                    st.session_state.pdf_text,
                    schema=st.session_state.schema or None,
                )
            st.session_state.probes        = probes
            st.session_state.probe_answers = [""] * len(probes)
            st.session_state.stage         = "probing"
            score_msg = (
                f"You scored **{result['correct']}/{result['total']}** "
                f"({result['score_pct']}%). "
                f"I've prepared **{len(probes)} targeted follow-up question(s)** "
                "to probe the concepts you missed. Answer them below."
            )
        else:
            st.session_state.stage = "assessed"
            with st.spinner("Generating your final assessment…"):
                report = generate_final_assessment(
                    result, [], st.session_state.pdf_text,
                    schema=st.session_state.schema or None,
                )
            st.session_state.final_report = report
            score_msg = f"Perfect — **{result['correct']}/{result['total']}**! Assessment below."

        st.session_state.chat_history.append({"role": "assistant", "content": score_msg})
        st.rerun()


# ---------------------------------------------------------------------------
# STAGE: PROBING
# ---------------------------------------------------------------------------

elif st.session_state.stage == "probing" and st.session_state.probes:
    st.divider()

    result = st.session_state.eval_result
    if result.get("results"):
        st.subheader("Main Quiz Results")
        for r in result["results"]:
            icon = "✅" if r["is_correct"] else "❌"
            topic_str = f" [{r.get('topic','')}]" if r.get("topic") else ""
            with st.expander(f"{icon}{topic_str} {r['question'][:80]}…"):
                st.markdown(f"**Your answer:**\n```sql\n{r['student_answer'] or '(blank)'}\n```")
                if not r["is_correct"]:
                    st.markdown(f"**Reference answer:**\n```sql\n{r['correct_answer']}\n```")
                    if r.get("concepts") or r.get("tables_used"):
                        st.markdown(
                            _concept_pills(r.get("concepts", []), r.get("tables_used", [])),
                            unsafe_allow_html=True,
                        )
                st.caption(r["brief_feedback"])

    st.subheader("Follow-Up Probe Questions")
    st.info(
        "These questions target the exact SQL concept you struggled with. "
        "Keep the schema diagram in the sidebar open for reference!"
    )

    probe_answers: list[str] = []
    for i, p in enumerate(st.session_state.probes):
        st.markdown(
            f"**Probe {i+1}** — "
            f"<span style='background:#fef3e2;color:#e37400;border-radius:4px;"
            f"padding:2px 8px;font-size:12px;'>{p['concept_tag']}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"*Originally missed:* {p['source_question'][:90]}…")
        st.markdown(f"> **{p['probe_question']}**")
        if p.get("tables_used"):
            st.markdown(
                _concept_pills(p.get("concepts", []), p.get("tables_used", [])),
                unsafe_allow_html=True,
            )
        val = st.text_area(
            "Your answer:",
            value=st.session_state.probe_answers[i] if i < len(st.session_state.probe_answers) else "",
            key=f"probe_{i}",
            height=80,
            placeholder="SELECT ...",
        )
        probe_answers.append(val)
        st.markdown("---")

    if st.button("Submit Probe Answers", type="primary"):
        st.session_state.probe_answers = probe_answers
        with st.spinner("Evaluating probe answers…"):
            graded = evaluate_probes(
                st.session_state.probes,
                probe_answers,
                st.session_state.pdf_text,
                schema=st.session_state.schema or None,
            )
        st.session_state.graded_probes = graded
        with st.spinner("Generating your personalised assessment…"):
            report = generate_final_assessment(
                st.session_state.eval_result,
                graded,
                st.session_state.pdf_text,
                schema=st.session_state.schema or None,
            )
        st.session_state.final_report = report
        st.session_state.stage        = "assessed"
        still_wrong = sum(1 for p in graded if not p["probe_is_correct"])
        msg = (
            f"Probe grading done. "
            f"**{len(graded) - still_wrong}/{len(graded)}** probe(s) correct. "
            "Your full assessment is below."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": msg})
        st.rerun()


# ---------------------------------------------------------------------------
# STAGE: ASSESSED
# ---------------------------------------------------------------------------

elif st.session_state.stage == "assessed":
    st.divider()

    result = st.session_state.eval_result
    if result.get("results"):
        st.subheader("Quiz Recap")
        for r in result["results"]:
            icon = "✅" if r["is_correct"] else "❌"
            topic_str = f" [{r.get('topic','')}]" if r.get("topic") else ""
            with st.expander(f"{icon}{topic_str} {r['question'][:80]}…", expanded=False):
                st.markdown(f"**Your answer:**\n```sql\n{r['student_answer'] or '(blank)'}\n```")
                if not r["is_correct"]:
                    st.markdown(f"**Reference answer:**\n```sql\n{r['correct_answer']}\n```")
                st.caption(r["brief_feedback"])

    if st.session_state.graded_probes:
        st.subheader("Probe Recap")
        for p in st.session_state.graded_probes:
            icon = "✅" if p["probe_is_correct"] else "❌"
            with st.expander(f"{icon} [{p['concept_tag']}] {p['probe_question'][:70]}…", expanded=False):
                st.markdown(f"**Your answer:**\n```sql\n{p['probe_student_answer'] or '(blank)'}\n```")
                st.markdown(f"**Reference:**\n```sql\n{p['probe_answer_ref']}\n```")
                st.caption(p["probe_feedback"])

    st.subheader("Personalised Assessment")
    st.markdown(st.session_state.final_report)
    st.info("Want another quiz? Say `start a quiz` above, or hit **Reset Quiz** in the sidebar.")


# ---------------------------------------------------------------------------
# STAGE: IDLE
# ---------------------------------------------------------------------------

elif st.session_state.stage == "idle":
    if not st.session_state.bank:
        st.info("Upload **question_bank.json** in the sidebar and click **Load Question Bank** to begin.")
    else:
        n_easy   = sum(1 for q in st.session_state.bank if q.get("section") == "Easy")
        n_medium = sum(1 for q in st.session_state.bank if q.get("section") == "Medium")
        n_hard   = sum(1 for q in st.session_state.bank if q.get("section") == "Hard")
        st.success(
            f"Question bank loaded — **{len(st.session_state.bank)} questions** "
            f"({n_easy} Easy · {n_medium} Medium · {n_hard} Hard). "
            "Type `start a quiz` in the chat above!"
        )
