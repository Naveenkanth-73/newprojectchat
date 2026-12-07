
from modules.embedding_engine import embed_text
from modules.chroma_store import ChromaStore


class RetrievalEngine:

    def __init__(self, top_k=3):
        self.top_k = top_k
        self.store = ChromaStore()

    def retrieve(self, question):
        """
        Search the database for document sections
        relevant to the user's question.
        """

        if not question or not question.strip():
            return []

        # Convert question into an embedding
        query_embedding = embed_text(question)

        # Search ChromaDB
        results = self.store.search(
            query_embedding=query_embedding,
            top_k=self.top_k
        )

        return results
