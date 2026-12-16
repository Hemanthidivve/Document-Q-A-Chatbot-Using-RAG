"""llm.py - Prompts and calls to the LLM (Groq)."""

import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()  # reads GROQ_API_KEY from the .env file

# Models are tried in this order; the first one that works is used
MODELS = ["openai/gpt-oss-20b", "llama-3.1-8b-instant"]

NOT_FOUND = "I could not find this in the document."

PROMPT_TEMPLATE = """You are a helpful study assistant. Answer ONLY using the context below.
If the answer is not in the context, say exactly: {not_found}
Do not use outside knowledge and do not guess.

Explain in simple language:
- Start with a one-line direct answer or definition.
- Then give the key points as short bullet points.
- Mention the page number(s) you used, like (Page 2).

Context:
{context}

Question: {question}

Answer:"""

REWRITE_TEMPLATE = """Below is a short conversation and a new question from the user.
Rewrite the new question so it can be understood on its own, without the conversation.
- Replace words like "it", "this", "that", "they" with what they refer to.
- If the question is already clear on its own, return it unchanged.
- Output ONLY the rewritten question, nothing else.

Conversation:
{history}

New question: {question}

Standalone question:"""


def get_api_key():
    """Return the Groq API key, or None if it is missing."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        return None
    return key


def call_llm(prompt, temperature=0):
    """Send a prompt to the LLM and return the reply text.

    Tries each model in MODELS until one works.
    """
    api_key = get_api_key()
    if api_key is None:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to the .env file and restart the app."
        )

    client = Groq(api_key=api_key)
    last_error = None
    for model in MODELS:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,  # 0 = most factual
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            last_error = e  # this model failed, try the next one
    raise RuntimeError(f"LLM request failed: {last_error}")


def build_prompt(question, retrieved_chunks):
    """Join the retrieved chunks (with page numbers) into one prompt."""
    context = "\n\n".join(
        f"[Page {c['page']}]\n{c['text']}" for c in retrieved_chunks
    )
    return PROMPT_TEMPLATE.format(
        not_found=NOT_FOUND, context=context, question=question
    )


def ask_llm(question, retrieved_chunks):
    """Answer a question using only the retrieved chunks."""
    return call_llm(build_prompt(question, retrieved_chunks))


def rewrite_question(question, history):
    """Turn a follow-up (like 'why is it needed?') into a standalone question.

    `history` is the list of earlier messages. If anything goes wrong,
    the original question is returned, so chat never breaks.
    """
    if not history:
        return question

    recent = history[-4:]  # last 2 question/answer pairs are enough
    convo = "\n".join(
        f"{m['role'].capitalize()}: {m['content'][:500]}" for m in recent
    )
    try:
        rewritten = call_llm(
            REWRITE_TEMPLATE.format(history=convo, question=question)
        ).strip().strip('"')
    except Exception:
        return question

    # Ignore empty or suspiciously long rewrites
    if not rewritten or len(rewritten) > 300:
        return question
    return rewritten