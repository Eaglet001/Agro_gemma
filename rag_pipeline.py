# rag_pipeline.py

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA

import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from gemma_engine import GemmaEngine

# Load FAISS index and metadata
index = faiss.read_index("Index/Agro_index.faiss")
with open("Index/Agro_chunks.json") as f:
    metadata = json.load(f)

# Sentence embedding model
embed_model = SentenceTransformer("C:/Users/david/OneDrive/Desktop/agrogemma_rag/all-MiniLM-L6-v2-local")

# Load Gemma engine
llm_engine = GemmaEngine()

# RAG context retriever
def retrieve_context(question, k=3):
    q_emb = embed_model.encode([question])
    D, I = index.search(np.array(q_emb), k)
    return [metadata[i]["text"] for i in I[0]]

def ask(question):
    print("🔍 Retrieving context for question:", question)
    chunks = retrieve_context(question)
    
    print("📄 Retrieved context chunks:")
    for chunk in chunks:
        print(f" - {chunk}")

    context = "\n".join(f"- {chunk}" for chunk in chunks)

    # Use system + user message (chat format)
    system_message = (
        "You are AgroGemma, an offline AI assistant for African farmers. "
        "Use the following context to answer clearly and simply:\n"
        + context
    )

    print("🤖 AgroGemma is thinking...")

    try:
        response = llm_engine.chat(
            user_message=question,
            system_message=system_message,
            max_tokens=300
        )
        print("🧠 Answer:")
        print(response)
        return response
    except Exception as e:
        print("💥 Error during chat:", e)
        return "Sorry, I couldn't generate a response."


if __name__ == "__main__":
    ask("How do I plant cassava?")
