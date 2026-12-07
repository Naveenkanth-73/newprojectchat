
def chunk_documents(records, chunk_size=1000, overlap=200):
    """
    Split document records into smaller overlapping chunks.

    Args:
        records: List of document records from document_loader.
        chunk_size: Maximum target chunk size in characters.
        overlap: Number of overlapping characters between chunks.

    Returns:
        List of text chunks with metadata.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    chunks = []
    step = chunk_size - overlap

    for record in records:

        text = record.get("text", "").strip()
        metadata = record.get("metadata", {}).copy()

        if not text:
            continue

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunk_metadata = metadata.copy()
                chunk_metadata["chunk_number"] = len(chunks) + 1

                chunks.append({
                    "text": chunk_text,
                    "metadata": chunk_metadata
                })

            if end >= len(text):
                break

            start += step

    return chunks
