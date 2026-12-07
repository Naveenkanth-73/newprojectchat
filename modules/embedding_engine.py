
import ollama

EMBEDDING_MODEL = "nomic-embed-text:latest"


def embed_text(text):
    """Convert a single text into an embedding vector."""

    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response["embeddings"][0]


def embed_chunks(chunks):
    """
    Convert document chunks into embedding vectors.

    Returns a list of embeddings in the same order as chunks.
    """

    if not chunks:
        return []

    texts = [
        chunk["text"]
        for chunk in chunks
        if chunk.get("text", "").strip()
    ]

    if not texts:
        return []

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts
    )

    return response["embeddings"]
