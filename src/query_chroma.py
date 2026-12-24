import sys
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = ".chroma_db"
COLLECTION_NAME = "aikass_docs"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python src/query_chroma.py "your question here"')
        sys.exit(1)

    query = " ".join(sys.argv[1:]).strip()

    # 1. Connect to the existing persistent ChromaDB collection
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    # 2. Embed the query with the exact same model used during indexing
    model = SentenceTransformer(MODEL_NAME)
    query_vec = model.encode(
        query,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    # 3. Query ChromaDB for the top K closest vectors
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=TOP_K,
    )

    # ChromaDB supports batch queries, so outputs are lists of lists;
    # index [0] grabs the results for our single query.
    ids = results["ids"][0]
    documents = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]

    print(f"\nQuery: {query}")
    print("=" * 60)

    for rank, (chunk_id, doc, dist, meta) in enumerate(
        zip(ids, documents, distances, metadatas), start=1
    ):
        similarity = 1.0 - dist
        preview = doc[:300].replace("\n", " ")
        print(
            f"\nRank #{rank} | {chunk_id} | Source: {meta.get('source')} | "
            f"Distance: {dist:.4f} | Similarity: {similarity:.4f}"
        )
        print(f"Preview: {preview}...")


if __name__ == "__main__":
    main()
