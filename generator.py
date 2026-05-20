"""
generator.py — GPT-4o answer generation grounded in retrieved source chunks.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

CHAT_MODEL = "gpt-4o"

SYSTEM_PROMPT = """You are a precise document assistant. Your job is to answer questions \
using ONLY the context passages provided below.

Rules you must follow:
1. Every factual claim MUST be followed by a citation in the form [Source N] where N \
   matches the passage number in the context.
2. If the answer cannot be found in the provided passages, say exactly: \
   "I could not find an answer in the provided document."
3. Do not speculate, infer beyond what is written, or use outside knowledge.
4. Keep answers concise and well-structured.
5. Quote brief exact phrases from the source where they add precision."""


def build_context_block(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a numbered context block for the prompt.

    Each chunk is labelled [Source N] so the model can cite them by number.

    Args:
        chunks: List of dicts with key ``text`` (from retriever.search).

    Returns:
        Multi-line string ready to inject into the user message.
    """
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[Source {i}]\n{chunk['text'].strip()}")
    return "\n\n".join(lines)


def generate_answer(question: str, chunks: list[dict]) -> str:
    """
    Call GPT-4o with the retrieved chunks as grounding context and return the answer.

    temperature=0 makes output deterministic and reduces hallucination risk.
    The system prompt enforces citation discipline so every claim is traceable
    back to a numbered source passage.

    Args:
        question: The user's natural-language question.
        chunks: Top-k retrieved chunks from retriever.search (dicts with ``text``).

    Returns:
        The model's answer string, with inline [Source N] citations.

    Raises:
        openai.OpenAIError: On API failure.
        ValueError: If no chunks are provided (nothing to ground the answer).
    """
    if not chunks:
        raise ValueError("No context chunks supplied — cannot generate a grounded answer.")

    context_block = build_context_block(chunks)

    user_message = f"""Use the context passages below to answer the question.

--- CONTEXT ---
{context_block}
--- END CONTEXT ---

Question: {question}"""

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,       # deterministic output reduces hallucination
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ],
    )

    return response.choices[0].message.content
