from pathlib import Path
import json
import sys
import numpy as np
from numpy._core.multiarray import dtype
from sentence_transformers import SentenceTransformer

EMBEDDINGS_PATH = Path("data/embeddings/embeddings.jsonl")
TOP_K = 3
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def load_embeddings(path: Path) -> tuple[list[dict], np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Embeddings not found: {path.resolve()}")
    
    records: list[dict] = []
    vectors: list[list[float]] = []

    with path.open("r", encoding = "utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            records.append(
                    {
                        "chunk_id": record["chunk_id"], 
                        "text": record["text"]
                    }
            )
            vectors.append(record["embedding"])

    matrix = np.array(vectors, dtype = np.float32)
    return records, matrix

def retrieve(query: str, records: list[dict],matrix: np.ndarray, model: SentenceTransformer, top_k: int = TOP_K,) -> list[tuple[dict,float]]:
    query_vec = model.encode(query, normalize_embeddings = True, show_progress_bar=False)

    scores = matrix @ query_vec

    ranked_indices = np.argsort(scores)[::-1][:top_k]
    results: list[tuple[dict, float]]  = []
    for idx in ranked_indices:
        results.append((records[idx], float(scores[idx])))
    
    return results


    

def main():
    if len(sys.argv) < 2:
        print('Usage: python src/retrieve.py "Your question"')
        sys.exit(1)

    query = " ".join(sys.argv[1:]).strip()


    records, matrix = load_embeddings(EMBEDDINGS_PATH)
    print(f"Loaded {len(records)} chunks")
    print(f"Matrix shape: {matrix.shape}")
    print(f"First chunk ID: {records[0]['chunk_id']}")
    
    model = SentenceTransformer(MODEL_NAME)

    results = retrieve(query, records, matrix, model, top_k = 10)
    print(f"Query: {query}") 
    print("="*60)

    for rank, (record,score) in enumerate(results, start=1):
        preview = record["text"][:300].replace("\n", " ")
        print(f"\nRank #{rank} | {record['chunk_id']} | Score: {score:.4f}")
        print(f"Preview: {preview}...")


if __name__ == "__main__":
    main()

        


