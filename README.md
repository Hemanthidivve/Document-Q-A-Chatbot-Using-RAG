# 📄 Document Q&A Chatbot using RAG

Upload a PDF and ask questions. The chatbot answers **only from the PDF** and
shows the **page number and source text** for every answer.

## Features
- Answers grounded in the document, with page numbers and relevance scores
- Says "I could not find this in the document" instead of guessing
- Follow-up questions understood using recent chat history
- Saved PDFs and chat history (SQLite), with a separate FAISS index per PDF
- Study tools: summary and exam questions (short / long / multiple choice)
- Handles empty, scanned and password-protected PDFs, and a missing API key

## How it works
PDF → clean text → chunks (800 chars, 100 overlap) → embeddings
(all-MiniLM-L6-v2) → FAISS index → top 4 similar chunks → LLM (Groq) →
answer + sources

## Tech stack
Python, PyPDF, sentence-transformers, FAISS, Groq API, Streamlit, SQLite

## Run locally
```bash
pip install -r requirements.txt
```
Create a `.env` file:
```
GROQ_API_KEY=your_key_here
```
Then run:
```bash
streamlit run app.py
```

## Project structure
```
app.py           Streamlit UI
loader.py        read PDF, clean text, split into chunks
embeddings.py    embeddings + FAISS index (build / save / load)
retriever.py     top-4 similarity search
llm.py           prompts and LLM calls
study_tools.py   summary and exam questions
database.py      SQLite storage for PDFs and chat history
```

## Limitations
- Scanned PDFs (images only) are not supported (no OCR)
- Only the top 4 passages are used per question
- Summary and exam questions use up to 12 evenly spread passages from the
  chosen page range
