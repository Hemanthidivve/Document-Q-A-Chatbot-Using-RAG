"""retriever.py - Find the chunks most similar to a question."""

from embeddings import embed_texts

TOP_K = 4        # number of chunks to return
MIN_SCORE = 0.20  # chunks less similar than this are ignored (raise/lower to tune)


def retrieve(question, index, chunks, k=TOP_K):
    """Return up to k relevant chunks: {"page", "text", "score"}.

    Chunks below MIN_SCORE are dropped, so an unrelated question gives [].
    """
    question_vector = embed_texts([question])
    k = min(k, len(chunks))
    scores, ids = index.search(question_vector, k)

    results = []
    for score, i in zip(scores[0], ids[0]):
        if i == -1 or score < MIN_SCORE:
            continue
        results.append({
            "page": chunks[i]["page"],
            "text": chunks[i]["text"],
            "score": float(score),
        })
    return results