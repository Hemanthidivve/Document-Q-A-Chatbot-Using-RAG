"""loader.py - Read a PDF page by page, clean the text and split it into chunks."""

import re

from pypdf import PdfReader

CHUNK_SIZE = 800     # characters per chunk
CHUNK_OVERLAP = 100  # characters shared between neighbouring chunks


def clean_text(text):
    """Fix messy PDF text: broken bullet symbols and extra spaces/newlines."""
    text = re.sub(r"[\uf000-\uf8ff]", "•", text)  # private-use symbols (show as boxes)
    text = text.replace("\ufffd", "•")            # replacement character
    text = re.sub(r"\s+", " ", text)              # collapse spaces and line breaks
    return text.strip()


def read_pdf_pages(pdf_file):
    """Read a PDF and return a list of (page_number, text) tuples.

    Raises ValueError if the PDF is unreadable, empty or scanned.
    """
    try:
        reader = PdfReader(pdf_file)
    except Exception as e:
        raise ValueError(f"Could not open the PDF: {e}")

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("This PDF is password protected.")

    if len(reader.pages) == 0:
        raise ValueError("The PDF has no pages.")

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append((page_number, text))

    if not pages:
        raise ValueError(
            "No text found in this PDF. It may be a scanned document "
            "(images only). Please upload a PDF with selectable text."
        )
    return pages


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping chunks without cutting words in half."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Move the end back to the last space so we don't cut a word
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + overlap:
                end = space

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break

        # Next chunk starts a little earlier (overlap), at the start of a word
        start = max(end - overlap, start + 1)
        next_space = text.find(" ", start, end)
        if next_space != -1:
            start = next_space + 1
    return chunks


def load_and_chunk(pdf_file):
    """Read the PDF and return chunks: [{"page": 1, "text": "..."}, ...]"""
    pages = read_pdf_pages(pdf_file)
    all_chunks = []
    for page_number, text in pages:
        for piece in split_text(text):
            all_chunks.append({"page": page_number, "text": piece})
    return all_chunks