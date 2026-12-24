import os
import sys
import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer
import socket

_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_getaddrinfo(*args, **kwargs):
    return [r for r in _orig_getaddrinfo(*args, **kwargs) if r[0] == socket.AF_INET]
socket.getaddrinfo = _ipv4_getaddrinfo
CHROMA_DIR = ".chroma_db"
COLLECTION_NAME = "aikass_docs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODELS = ["gemini-3.8-flash", "gemini-2.5-flash-lite"]
TOP_K = 3


def retrieve_chunks(query: str, top_k: int = TOP_K) -> list[dict]:
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    embedder = SentenceTransformer(EMBED_MODEL)
    query_vec = embedder.encode(
        query,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k,
    )

    chunks = []
    for chunk_id, doc, dist, meta in zip(
        results["ids"][0],
        results["documents"][0],
        results["distances"][0],
        results["metadatas"][0],
    ):
        chunks.append(
            {
                "chunk_id": chunk_id,
                "source": meta.get("source", "unknown"),
                "similarity": 1.0 - dist,
                "text": doc,
            }
        )
    return chunks


def build_prompt(query: str, chunks: list[dict]) -> str:
    context_blocks = []
    for c in chunks:
        context_blocks.append(
            f"[Chunk: {c['chunk_id']} | Source: {c['source']}]\n{c['text']}"
        )
    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are AIKASS, a personal knowledge assistant.
Answer the user's question using ONLY the context chunks below.
Rules:
1. Cite the source for every key claim using the exact format [Chunk: chunk_id].
2. If the context does not contain enough information to answer, say: "I don't have enough information in your documents to answer that."
3. Be concise, accurate, and direct.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""


def generate_answer(prompt: str) -> str:
    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError("GEMINI_API_KEY not found. Check your .env file.")

    client = genai.Client()
    last_error = None
    for model_name in LLM_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            last_error = e
            print(f"[warn] {model_name} failed ({e}), trying next model...")
    raise last_error

def main() -> None:
    load_dotenv()  # loads GEMINI_API_KEY from .env into os.environ

    if len(sys.argv) < 2:
        print('Usage: python src/rag.py "your question here"')
        sys.exit(1)

    query = " ".join(sys.argv[1:]).strip()
    chunks = retrieve_chunks(query, top_k=TOP_K)
    prompt = build_prompt(query, chunks)
    answer = generate_answer(prompt)

    print(f"\nQuestion: {query}")
    print("=" * 60)
    print(f"\n{answer}\n")
    print("=" * 60)
    print("Retrieved Sources:")
    for c in chunks:
        print(f"  - {c['chunk_id']} ({c['source']}) | Similarity: {c['similarity']:.4f}")


if __name__ == "__main__":
    main()
