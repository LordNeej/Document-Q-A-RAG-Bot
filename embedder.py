"""
embedder.py — PDF parsing, semantic chunking, and OpenAI embedding generation.
"""

import os
import io
import tiktoken
import PyPDF2
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 500       # max tokens per chunk
CHUNK_OVERLAP = 50     # tokens shared between adjacent chunks


def extract_text_from_pdf(pdf_file) -> str:
    """
    Parse a PDF file (file-like object or path) and return all text.

    PyPDF2 reads page-by-page; pages are joined with newlines so paragraph
    boundaries survive across page breaks.
    """
    reader = PyPDF2.PdfReader(pdf_file)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split *text* into overlapping token windows and return a list of string chunks.

    Uses tiktoken (cl100k_base encoding, compatible with GPT-4 and
    text-embedding-3-small) so chunk sizes are measured in real tokens,
    not characters, giving accurate context-window budgeting.

    Args:
        text: Raw text extracted from the PDF.
        chunk_size: Maximum tokens per chunk.
        overlap: How many tokens the next chunk reuses from the current one.

    Returns:
        List of text chunks, each at most *chunk_size* tokens.
    """
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text_str = enc.decode(chunk_tokens)
        chunks.append(chunk_text_str)
        # Advance by (chunk_size - overlap) so the next chunk shares *overlap* tokens
        start += chunk_size - overlap

    return chunks


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """
    Send *chunks* to the OpenAI Embeddings API and return a list of float vectors.

    text-embedding-3-small produces 1536-dimensional vectors.  The whole batch
    is sent in one API call (OpenAI supports up to 2048 texts per request).

    Args:
        chunks: List of text strings to embed.

    Returns:
        List of embedding vectors in the same order as *chunks*.

    Raises:
        openai.OpenAIError: Propagated from the SDK on API failure.
    """
    if not chunks:
        return []

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=chunks,
    )
    # SDK returns objects sorted by index, so order matches input
    return [item.embedding for item in response.data]


def process_pdf(pdf_file) -> tuple[list[str], list[list[float]]]:
    """
    Full pipeline: parse PDF → chunk → embed.

    Args:
        pdf_file: File-like object (e.g. from Streamlit's file_uploader) or a path string.

    Returns:
        (chunks, embeddings) — parallel lists where chunks[i] corresponds to embeddings[i].

    Raises:
        ValueError: If no text could be extracted from the PDF.
        openai.OpenAIError: On embedding API failure.
    """
    text = extract_text_from_pdf(pdf_file)
    if not text.strip():
        raise ValueError("No readable text found in the uploaded PDF.")

    chunks = chunk_text(text)
    embeddings = embed_chunks(chunks)
    return chunks, embeddings
