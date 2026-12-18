import os
from typing import Optional

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
import streamlit as st

# Load environment variables from .env in the project root
load_dotenv()

MODEL_ID = "openai/gpt-oss-120b"
RESPONSE_LANGUAGES = [
    "English",
    "Spanish",
    "French",
    "German",
    "Portuguese",
    "Hindi",
    "Arabic",
    "Japanese",
    "Chinese (Simplified)",
]


def get_response_language() -> str:
    return st.session_state.get("response_language", "English")


def get_language_instruction() -> str:
    return (
        f"Write the response entirely in {get_response_language()}. "
        "Preserve the source's meaning and factual details."
    )


def get_api_key() -> Optional[str]:
    """Retrieve and validate GROQ_API_KEY from environment."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_api_key_here":
        return None
    return key


def get_groq_client(api_key: str) -> Groq:
    """Create a Groq client using the validated API key."""
    return Groq(api_key=api_key)


def extract_pdf_text(uploaded_file) -> tuple[Optional[str], Optional[str]]:
    """Extract text from an uploaded PDF file-like object.

    Returns:
        (extracted_text, error_message)
    """
    try:
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                return None, "This PDF is password-protected and could not be read."

        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(f"--- Page {idx} ---\n{text.strip()}")

        combined = "\n\n".join(pages_text).strip()
        if not combined:
            return None, "No readable text could be extracted from this PDF (it may be scanned images)."
        return combined, None
    except Exception as exc:
        return None, f"Failed to read PDF file: {exc}"


def extract_txt_text(uploaded_file) -> tuple[Optional[str], Optional[str]]:
    """Extract UTF-8/fallback text from an uploaded .txt file."""
    try:
        uploaded_file.seek(0)
        raw_bytes = uploaded_file.read()
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        if not text:
            return None, "The uploaded .txt file is empty."
        return text, None
    except Exception as exc:
        return None, f"Failed to read text file: {exc}"


def count_words(text: str) -> int:
    """Count whitespace-separated words accurately."""
    return len(text.split())


def generate_response(
    client: Groq,
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.3,
) -> tuple[Optional[str], Optional[str]]:
    """Call Groq safely and return (response_text, error_message)."""
    try:
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages,
            temperature=temperature,
        )
        output = (response.choices[0].message.content or "").strip()
        if not output:
            return None, "The model returned an empty response. Please try again."
        return output, None
    except Exception as exc:
        return None, f"Groq API error: {exc}"


def render_summariser(client: Groq) -> None:
    st.header("AI Text Summariser")
    st.caption("Paste long text or upload a `.txt` / `.pdf` file and choose your preferred summary format.")

    if "summary_result" not in st.session_state:
        st.session_state.summary_result = None

    input_mode = st.radio(
        "Choose input source",
        options=["Paste Text", "Upload File (.txt or .pdf)"],
        horizontal=True,
    )

    source_text = ""

    if input_mode == "Paste Text":
        source_text = st.text_area(
            "Enter or paste your text",
            height=220,
            placeholder="Paste an article, report, notes, or any long passage here...",
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload a .txt or .pdf document",
            type=["txt", "pdf"],
            key="summariser_file",
        )
        if uploaded_file is not None:
            file_ext = os.path.splitext(uploaded_file.name)[1].lower()
            if file_ext == ".pdf":
                text, err = extract_pdf_text(uploaded_file)
            else:
                text, err = extract_txt_text(uploaded_file)

            if err:
                st.error(err)
            elif text:
                source_text = text
                with st.expander("Preview extracted text", expanded=False):
                    st.text(source_text[:3000] + ("..." if len(source_text) > 3000 else ""))

    format_col, length_col, tone_col = st.columns(3)
    with format_col:
        summary_format = st.selectbox(
            "Summary format",
            options=["Bullet Points", "Short Paragraph", "Detailed Summary"],
        )
    with length_col:
        summary_length = st.selectbox(
            "Summary length",
            options=["Brief", "Balanced", "Detailed"],
        )
    with tone_col:
        summary_tone = st.selectbox(
            "Summary tone",
            options=["Professional", "Plain language", "Executive"],
        )

    if st.button("Generate Summary", type="primary"):
        st.session_state.summary_result = None
        cleaned = source_text.strip()
        if not cleaned:
            st.warning("Please provide some text or upload a readable `.txt` or `.pdf` file first.")
            return

        format_instructions = {
            "Bullet Points": "Provide a clear, scannable summary formatted as concise bullet points covering all key takeaways.",
            "Short Paragraph": "Provide a concise, cohesive summary in a single short paragraph (around 4–6 sentences).",
            "Detailed Summary": "Provide a thorough, structured summary with clear headings or sections capturing key arguments, data, and conclusions.",
        }
        length_instructions = {
            "Brief": "Keep the summary very concise, focusing only on the most important points.",
            "Balanced": "Use a moderate level of detail while keeping the summary easy to scan.",
            "Detailed": "Include more supporting details and context while remaining faithful to the source.",
        }
        tone_instructions = {
            "Professional": "Use a polished, professional tone.",
            "Plain language": "Use simple, accessible language and explain jargon where possible.",
            "Executive": "Emphasize decisions, outcomes, risks, and the most important takeaways.",
        }

        prompt = (
            f"{format_instructions[summary_format]}\n"
            f"{length_instructions[summary_length]}\n"
            f"{tone_instructions[summary_tone]}\n"
            f"Do not invent facts outside the provided text.\n\n"
            f"TEXT TO SUMMARISE:\n{cleaned}"
        )

        with st.spinner(f"Summarising with {MODEL_ID}..."):
            summary, err = generate_response(
                client=client,
                prompt=prompt,
                system_instruction=(
                    "You are a precise, objective text summarisation assistant. "
                    f"{get_language_instruction()}"
                ),
                temperature=0.2,
            )

        if err:
            st.error(err)
            return

        st.session_state.summary_result = {
            "text": summary,
            "original_word_count": count_words(cleaned),
            "language": get_response_language(),
        }

    result = st.session_state.summary_result
    if result:
        st.subheader(f"Summary · {result['language']}")
        st.markdown(result["text"])

        col1, col2, col3 = st.columns(3)
        original_words = result["original_word_count"]
        summary_words = count_words(result["text"])
        col1.metric("Original Word Count", f"{original_words:,}")
        col2.metric("Summarised Word Count", f"{summary_words:,}")
        reduction = round(((original_words - summary_words) / original_words) * 100, 1) if original_words > 0 else 0.0
        col3.metric("Word Reduction", f"{reduction}%")

        download_col1, download_col2 = st.columns(2)
        with download_col1:
            st.download_button(
                "Download summary (.txt)",
                data=result["text"],
                file_name="summary.txt",
                mime="text/plain",
                key="download_summary_txt",
            )
        with download_col2:
            st.download_button(
                "Download summary (.md)",
                data=result["text"],
                file_name="summary.md",
                mime="text/markdown",
                key="download_summary_md",
            )


def render_resume_analyser(client: Groq) -> None:
    st.header("AI Resume Analyser")
    st.caption("Upload a resume PDF or paste its text, then get ATS and job alignment feedback.")

    if "resume_analysis_result" not in st.session_state:
        st.session_state.resume_analysis_result = None

    resume_input_mode = st.radio(
        "Resume input",
        options=["Upload PDF", "Paste Text"],
        horizontal=True,
    )
    resume_file = None
    resume_text_input = ""
    if resume_input_mode == "Upload PDF":
        resume_file = st.file_uploader(
            "Upload Resume (PDF)",
            type=["pdf"],
            key="resume_pdf",
        )
    else:
        resume_text_input = st.text_area(
            "Paste resume text",
            height=220,
            placeholder="Paste the resume content here...",
            key="resume_text_input",
        )

    job_description = st.text_area(
        "Target Job Description (Optional)",
        height=180,
        placeholder="Paste the job posting here to check keyword match, missing skills, and role fit...",
    )

    if st.button("Analyse Resume", type="primary"):
        st.session_state.resume_analysis_result = None
        if resume_input_mode == "Upload PDF":
            if resume_file is None:
                st.warning("Please upload a resume PDF or switch to Paste Text.")
                return

            resume_text, err = extract_pdf_text(resume_file)
            if err or not resume_text:
                st.error(err or "Could not extract text from the uploaded resume PDF.")
                return
        else:
            resume_text = resume_text_input.strip()
            if not resume_text:
                st.warning("Please paste resume text before running the analysis.")
                return

        jd_section = (
            job_description.strip()
            if job_description.strip()
            else "No specific job description provided. Evaluate against general industry standards for the candidate's apparent role."
        )

        prompt = f"""
Write the evaluation in {get_response_language()}. Translate section headings if needed, but preserve these four sections in their listed order:

1. **Overall & ATS Compatibility Score (out of 100)**
   - Give a clear score like `XX / 100` and a brief 2–3 sentence rationale covering formatting, clarity, impact metrics, and keyword alignment.
2. **Key Strengths**
   - Bullet points highlighting strong skills, experience, projects, or measurable results.
3. **Missing Skills or Keywords**
   - Bullet points listing important skills, tools, certifications, or keywords missing relative to the target job description (or common role expectations if no JD was pasted).
4. **Actionable Suggestions to Improve the Resume**
   - Specific, practical edits (stronger action verbs, quantifying achievements, restructuring sections, tailoring summary).

RESUME CONTENT:
{resume_text}

TARGET JOB DESCRIPTION:
{jd_section}
"""

        with st.spinner("Analysing resume..."):
            analysis, api_err = generate_response(
                client=client,
                prompt=prompt,
                system_instruction=(
                    "You are an experienced technical recruiter and ATS resume specialist. "
                    "Be honest, constructive, specific, and grounded strictly in the provided resume and job description. "
                    f"{get_language_instruction()}"
                ),
                temperature=0.3,
            )

        if api_err:
            st.error(api_err)
            return

        st.session_state.resume_analysis_result = {
            "text": analysis,
            "language": get_response_language(),
        }

    analysis_result = st.session_state.resume_analysis_result
    if analysis_result:
        st.subheader(f"Resume Evaluation · {analysis_result['language']}")
        st.markdown(analysis_result["text"])
        download_col1, download_col2 = st.columns(2)
        with download_col1:
            st.download_button(
                "Download analysis (.txt)",
                data=analysis_result["text"],
                file_name="resume-analysis.txt",
                mime="text/plain",
                key="download_resume_analysis_txt",
            )
        with download_col2:
            st.download_button(
                "Download analysis (.md)",
                data=analysis_result["text"],
                file_name="resume-analysis.md",
                mime="text/markdown",
                key="download_resume_analysis_md",
            )


def render_pdf_chatbot(client: Groq) -> None:
    st.header("AI PDF Chatbot")
    st.caption("Upload a PDF and ask questions answered strictly from its contents.")

    if "pdf_chat_messages" not in st.session_state:
        st.session_state.pdf_chat_messages = []
    if "pdf_doc_name" not in st.session_state:
        st.session_state.pdf_doc_name = None
    if "pdf_doc_text" not in st.session_state:
        st.session_state.pdf_doc_text = None

    top_col1, top_col2 = st.columns([4, 1])
    with top_col1:
        pdf_file = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            key="chatbot_pdf",
        )
    with top_col2:
        st.write("")
        st.write("")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.pdf_chat_messages = []
            st.rerun()

    if pdf_file is not None:
        if st.session_state.pdf_doc_name != pdf_file.name:
            extracted, err = extract_pdf_text(pdf_file)
            if err or not extracted:
                st.session_state.pdf_doc_name = None
                st.session_state.pdf_doc_text = None
                st.error(err or "Could not extract text from this PDF.")
            else:
                st.session_state.pdf_doc_name = pdf_file.name
                st.session_state.pdf_doc_text = extracted
                st.session_state.pdf_chat_messages = []
                st.success(f"Loaded **{pdf_file.name}** ({count_words(extracted):,} words extracted).")
    elif st.session_state.pdf_doc_text:
        st.info(f"Active PDF in memory: **{st.session_state.pdf_doc_name}**")

    # Render chat history
    for msg in st.session_state.pdf_chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if st.session_state.pdf_chat_messages:
        transcript = "\n\n".join(
            f"## {'You' if msg['role'] == 'user' else 'Assistant'}\n\n{msg['content']}"
            for msg in st.session_state.pdf_chat_messages
        )
        st.download_button(
            "Download chat transcript (.txt)",
            data=transcript,
            file_name="pdf-chat-transcript.txt",
            mime="text/plain",
            key="download_pdf_chat_txt",
        )
        st.download_button(
            "Download chat transcript (.md)",
            data=f"# PDF Chat Transcript\n\n{transcript}",
            file_name="pdf-chat-transcript.md",
            mime="text/markdown",
            key="download_pdf_chat_md",
        )

    user_question = st.chat_input("Ask a question about the uploaded PDF...")

    if user_question is not None:
        cleaned_q = user_question.strip()
        if not cleaned_q:
            st.warning("Please enter a non-empty question.")
            return

        if not st.session_state.pdf_doc_text:
            st.warning("Please upload a readable PDF document first so I can answer questions from it.")
            return

        st.session_state.pdf_chat_messages.append({"role": "user", "content": cleaned_q})
        with st.chat_message("user"):
            st.markdown(cleaned_q)

        # Include recent conversation turns (excluding the latest just-appended message) for context
        history_turns = st.session_state.pdf_chat_messages[:-1][-8:]
        formatted_history = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in history_turns
        )

        system_instruction = (
            "You are a strict document Q&A assistant. Answer the user's question using ONLY facts "
            "explicitly present in the provided PDF TEXT. If the answer cannot be found in or directly "
            "inferred from the PDF TEXT, respond clearly: "
            "\"I cannot find that information in the uploaded PDF.\" "
            "Do not use outside knowledge or guess. The PDF text includes page markers in the form "
            "'--- Page N ---'. For each answer supported by the document, finish with a Sources line "
            "listing the relevant page numbers, such as 'Sources: Page 2, Page 5'. Cite only pages "
            "that contain evidence for the answer. "
            f"{get_language_instruction()}"
        )

        prompt = f"""
PDF TEXT:
{st.session_state.pdf_doc_text}

RECENT CONVERSATION:
{formatted_history if formatted_history else "None"}

CURRENT QUESTION:
{cleaned_q}
"""

        with st.chat_message("assistant"):
            with st.spinner("Searching PDF content..."):
                answer, err = generate_response(
                    client=client,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=0.1,
                )

            if err:
                st.error(err)
                # Remove the unanswered user message if API failed
                st.session_state.pdf_chat_messages.pop()
                return

            st.markdown(answer or "")
            st.session_state.pdf_chat_messages.append({"role": "assistant", "content": answer or ""})


def main() -> None:
    st.set_page_config(
        page_title="Groq AI Workspace",
        page_icon="✨",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        :root {
            --accent: #8b5cf6;
            --accent-bright: #a78bfa;
            --panel: rgba(17, 24, 39, 0.92);
            --border: rgba(167, 139, 250, 0.16);
        }

        html, body, [class*="css"] {
            font-family: Inter, "Segoe UI", sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 82% 8%, rgba(124, 58, 237, 0.18), transparent 24rem),
                radial-gradient(circle at 12% 75%, rgba(37, 99, 235, 0.10), transparent 22rem),
                #0b1020;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stToolbar"] {
            right: 1rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #111827 0%, #0d1324 100%);
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.25rem;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1 {
            font-size: 1.35rem;
            margin-bottom: 0.15rem;
        }

        [data-testid="stSidebar"] [role="radiogroup"] {
            gap: 0.35rem;
            background: rgba(255, 255, 255, 0.025);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0.45rem;
        }

        [data-testid="stSidebar"] [role="radio"] {
            border-radius: 10px;
            padding: 0.45rem 0.55rem;
        }

        [data-testid="stSidebar"] [role="radio"]:hover {
            background: rgba(139, 92, 246, 0.12);
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2.25rem;
            padding-bottom: 3.5rem;
        }

        .workspace-hero {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.5rem;
            margin-bottom: 1.25rem;
            padding: 1.35rem 1.5rem;
            border: 1px solid var(--border);
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.96), rgba(30, 41, 59, 0.72));
            box-shadow: 0 18px 50px rgba(2, 6, 23, 0.28);
        }

        .workspace-hero h1 {
            margin: 0;
            font-size: clamp(1.55rem, 3vw, 2.15rem);
            letter-spacing: -0.035em;
        }

        .workspace-hero p {
            margin: 0.35rem 0 0;
            color: #a8b0c2;
        }

        .model-pill {
            flex-shrink: 0;
            color: #ddd6fe;
            background: rgba(124, 58, 237, 0.14);
            border: 1px solid rgba(167, 139, 250, 0.28);
            border-radius: 999px;
            padding: 0.55rem 0.85rem;
            font-size: 0.78rem;
            font-weight: 700;
        }

        h2 {
            letter-spacing: -0.02em;
        }

        [data-testid="stTextArea"] textarea,
        [data-testid="stSelectbox"] > div,
        [data-testid="stFileUploader"] {
            border: 1px solid var(--border) !important;
            border-radius: 12px !important;
            background: rgba(17, 24, 39, 0.82) !important;
        }

        [data-testid="stTextArea"] textarea:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 1px var(--accent) !important;
        }

        [data-testid="stFileUploader"] section {
            background: rgba(17, 24, 39, 0.82);
            border-radius: 12px;
        }

        .stButton > button,
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-primary"] {
            border-radius: 10px;
            border: 1px solid rgba(167, 139, 250, 0.22);
            min-height: 2.8rem;
            font-weight: 700;
            transition: 160ms ease;
        }

        [data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #7c3aed, #9333ea);
            border: none;
            box-shadow: 0 10px 24px rgba(124, 58, 237, 0.22);
        }

        [data-testid="stBaseButton-primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 28px rgba(124, 58, 237, 0.32);
        }

        [data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1rem;
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--border);
            border-radius: 12px;
            background: rgba(17, 24, 39, 0.58);
        }

        [data-testid="stChatMessage"] {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: rgba(17, 24, 39, 0.82);
        }

        [data-testid="stChatInput"] {
            border: 1px solid var(--border);
            border-radius: 14px;
            background: #111827;
        }

        [data-testid="stAlert"] {
            border-radius: 12px;
        }

        hr {
            border-color: var(--border);
        }

        ::selection {
            background: rgba(139, 92, 246, 0.38);
        }

        @media (max-width: 640px) {
            .workspace-hero {
                align-items: flex-start;
                flex-direction: column;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="workspace-hero">
            <div>
                <h1>Groq AI Workspace</h1>
                <p>Summarise, analyse, and chat with documents.</p>
            </div>
            <div class="model-pill">MODEL · {MODEL_ID}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("AI Tools")
        tool = st.radio(
            "Select a tool",
            options=[
                "AI Text Summariser",
                "AI Resume Analyser",
                "AI PDF Chatbot",
            ],
        )
        st.selectbox(
            "AI response language",
            options=RESPONSE_LANGUAGES,
            key="response_language",
            help="Choose the language used for generated summaries, resume evaluations, and PDF answers.",
        )
        st.divider()
        st.caption(f"Model: `{MODEL_ID}`")

    api_key = get_api_key()
    if not api_key:
        st.warning(
            "**`GROQ_API_KEY` is missing or still set to the placeholder.**\n\n"
            "Add your Groq API key to `.env` as `GROQ_API_KEY=your_actual_key` and restart or refresh the app."
        )
        st.stop()

    client = get_groq_client(api_key)

    if tool == "AI Text Summariser":
        render_summariser(client)
    elif tool == "AI Resume Analyser":
        render_resume_analyser(client)
    elif tool == "AI PDF Chatbot":
        render_pdf_chatbot(client)


if __name__ == "__main__":
    main()
