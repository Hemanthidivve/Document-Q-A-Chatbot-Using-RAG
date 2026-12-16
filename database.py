"""database.py - Save PDFs and chat history in a small SQLite database (rag.db)."""

import json
import sqlite3

DB_PATH = "rag.db"


def get_connection():
    """Open a connection to the database; rows can be read like dictionaries."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the tables if they do not exist yet."""
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                file_hash TEXT UNIQUE NOT NULL,
                num_chunks INTEGER NOT NULL,
                uploaded_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)


def add_document(name, file_hash, num_chunks):
    """Save a new PDF record and return its id."""
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO documents (name, file_hash, num_chunks) VALUES (?, ?, ?)",
            (name, file_hash, num_chunks),
        )
        return cur.lastrowid


def get_documents():
    """Return all saved PDFs, newest first."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id):
    """Return one PDF record by id (or None)."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def get_document_by_hash(file_hash):
    """Find a PDF that was uploaded before, using its file hash (or None)."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
        ).fetchone()
    return dict(row) if row else None


def delete_document(doc_id):
    """Delete a PDF record and all its chat messages."""
    with get_connection() as conn:
        conn.execute("DELETE FROM messages WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def save_message(doc_id, role, content, sources=None):
    """Save one chat message (sources are stored as JSON text)."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO messages (doc_id, role, content, sources) VALUES (?, ?, ?, ?)",
            (doc_id, role, content, json.dumps(sources) if sources else None),
        )


def get_messages(doc_id):
    """Return the chat history of one PDF, oldest first."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT role, content, sources FROM messages WHERE doc_id = ? ORDER BY id",
            (doc_id,),
        ).fetchall()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "sources": json.loads(r["sources"]) if r["sources"] else [],
        }
        for r in rows
    ]


def clear_messages(doc_id):
    """Delete the chat history of one PDF (the PDF itself stays)."""
    with get_connection() as conn:
        conn.execute("DELETE FROM messages WHERE doc_id = ?", (doc_id,))