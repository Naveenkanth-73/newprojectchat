
import ollama

from modules.retrieval_engine import RetrievalEngine


CHAT_MODEL = "qwen2.5:3b"


class AnswerEngine:
    def __init__(self, top_k=3):
        self.retriever = RetrievalEngine(top_k=top_k)

    def answer_question(self, question):
        if not question or not question.strip():
            return {
                "answer": "Please enter a question.",
                "sources": []
            }

        results = self.retriever.retrieve(question)

        if not results:
            return {
                "answer": "The provided documents do not contain sufficient information to answer this question.",
                "sources": []
            }

        context_parts = []
        sources = []

        for result in results:
            metadata = result.get("metadata", {})
            source = metadata.get("source", "Unknown document")
            location = metadata.get("location", "")

            context_parts.append(
                f"Source: {source}\n"
                f"Location: {location}\n"
                f"Content: {result['text']}"
            )

            sources.append({
                "source": source,
                "location": location
            })

        context = "\n\n".join(context_parts)

        prompt = f"""
You are a strict document-based AI assistant.

Answer the user's question using ONLY the information
provided in the document context below.

Rules:
1. Do not use outside knowledge.
2. Do not invent or assume information.
3. If the answer is not available in the context,
   say that the provided documents do not contain
   sufficient information.
4. Give a clear and simple answer.
5. Do not make unsupported claims.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

        response = ollama.chat(
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return {
            "answer": response["message"]["content"],
            "sources": sources
        }
