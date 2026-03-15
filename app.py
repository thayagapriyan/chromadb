import chromadb
from chromadb.config import Settings

# 1. INITIALIZATION & PERSISTENCE
# This ensures your data stays on your disk in Plano, not just in RAM.
client = chromadb.PersistentClient(path="./chroma_storage")

# 2. COLLECTION CREATION
# We use 'cosine' similarity here, which is standard for text search.
collection = client.get_or_create_collection(
    name="engineering_knowledge_base",
    metadata={"hnsw:space": "cosine"} 
)

def run_lab():
    print("--- 1. Adding Data (Ingestion) ---")
    # We are adding different "domains" to test filtering later.
    collection.add(
        documents=[
            "AWS Lambda and Fargate allow for serverless compute scaling.",
            "Load balancers distribute incoming traffic across multiple targets.",
            "JavaScript closures capture the lexical environment of their parent.",
            "The event loop handles asynchronous callbacks in Node.js.",
            "HNSW builds a hierarchical graph for fast vector retrieval."
        ],
        metadatas=[
            {"category": "cloud", "priority": 1},
            {"category": "cloud", "priority": 2},
            {"category": "programming", "priority": 1},
            {"category": "programming", "priority": 3},
            {"category": "databases", "priority": 1}
        ],
        ids=["id_cloud_1", "id_cloud_2", "id_js_1", "id_js_2", "id_db_1"]
    )
    print("Data ingested successfully.\n")

    print("--- 2. Semantic Search (The 'Magic') ---")
    # Note: We don't use the word "scaling" or "compute" in our query.
    # The vector DB finds the 'meaning' of infrastructure.
    query_text = "How do I manage infrastructure without servers?"
    results = collection.query(
        query_texts=[query_text],
        n_results=1
    )
    print(f"Query: '{query_text}'")
    print(f"Top Result: {results['documents'][0][0]}\n")

    print("--- 3. Metadata Filtering ---")
    # This mimics a real-world scenario where you only want to search 
    # within a specific category (e.g., only 'programming' docs).
    filtered_results = collection.query(
        query_texts=["How does memory work?"],
        where={"category": "programming"},
        n_results=1
    )
    print("Query: 'How does memory work?' (Filtered to 'programming')")
    print(f"Result: {filtered_results['documents'][0][0]}\n")

    print("--- 4. Understanding Distance (Similarity Scores) ---")
    # The 'distances' field tells you how mathematically close the vectors are.
    # Closer to 0 = more similar (for Cosine).
    score_results = collection.query(
        query_texts=["Explain the event loop"],
        n_results=2
    )
    for doc, dist in zip(score_results['documents'][0], score_results['distances'][0]):
        print(f"Distance: {dist:.4f} | Doc: {doc}")

if __name__ == "__main__":
    run_lab()