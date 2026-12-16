"""study_tools.py - Summary and exam-question generators for the whole PDF."""

from llm import call_llm

MAX_CHUNKS = 12  # passages sent to the LLM (keeps us inside free-tier limits)

SUMMARY_PROMPT = """You are a study assistant. Using ONLY the context below, write a clear summary of the document.
- Group the key points under short topic headings.
- Use simple language and short bullet points.
- Mention page numbers like (Page 2).
Do not add information that is not in the context.

Context:
{context}

Summary:"""

QUESTION_PROMPT = """You are an exam question setter. Using ONLY the context below, create {count} {kind} questions that could be asked in an exam.
For each question give the answer and the page number it comes from, like (Page 2).
{format_rule}
Do not use outside knowledge.

Context:
{context}

Questions:"""

FORMAT_RULES = {
    "Short answer": "Keep each answer to 2-3 lines.",
    "Long answer": "Each answer should be a detailed paragraph or a few bullet points.",
    "Multiple choice": "Give 4 options (A-D) for each question and mark the correct option.",
}


def pick_chunks(chunks, start_page, end_page, max_chunks=MAX_CHUNKS):
    """Pick chunks from the page range, evenly spread if there are too many."""
    selected = [c for c in chunks if start_page <= c["page"] <= end_page]
    if len(selected) <= max_chunks:
        return selected
    step = len(selected) / max_chunks
    return [selected[int(i * step)] for i in range(max_chunks)]


def build_context(chunks):
    """Join chunks into one text block with page labels."""
    return "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in chunks)


def summarize(chunks, start_page, end_page):
    """Return (summary_text, number_of_passages_used)."""
    selected = pick_chunks(chunks, start_page, end_page)
    if not selected:
        raise ValueError("No text found in the selected pages.")
    prompt = SUMMARY_PROMPT.format(context=build_context(selected))
    return call_llm(prompt), len(selected)


def make_questions(chunks, start_page, end_page, kind, count):
    """Return (questions_text, number_of_passages_used)."""
    selected = pick_chunks(chunks, start_page, end_page)
    if not selected:
        raise ValueError("No text found in the selected pages.")
    prompt = QUESTION_PROMPT.format(
        count=count,
        kind=kind.lower(),
        format_rule=FORMAT_RULES[kind],
        context=build_context(selected),
    )
    return call_llm(prompt, temperature=0.3), len(selected)