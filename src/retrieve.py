from pathlib import Path
import json
import numpy as np

EMBEDDINGS_PATH = Path("data/embeddings/embeddings.jsonl")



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


def main():
    records, matrix = load_embeddings(EMBEDDINGS_PATH)
    print(f"Loaded {len(records)} chunks")
    print(f"Matrix shape: {matrix.shape}")
    print(f"First chunk ID: {records[0]['chunk_id']}")


if __name__ == "__main__":
    main()

        


