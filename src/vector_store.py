import pandas as pd
import chromadb
from google import genai
from config import GEMINI_API_KEY, PROCESSED_DATA,EMBEDDING_MODEL,CHROMA_DB_DIR,COLLECTION_NAME

client = genai.Client(api_key=GEMINI_API_KEY)

def embed_texts(texts):
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,)
    return [embedding.values for embedding in response.embeddings]

def get_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

def build_index(batch_size=100):
    df = pd.read_csv(PROCESSED_DATA)
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    # Always drop and recreate so stale embeddings never persist after a re-index.
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start:start+batch_size]

        # Skip rows that do not have usable text for embeddings.
        chunk = chunk[chunk['description'].notna()].copy()
        if chunk.empty:
            continue

        # Combine name + category + description so the embedding captures what the product IS,
        # not just the marketing copy. This prevents cross-category false matches.
        search_texts = (
            chunk['product_name'].fillna('').astype(str) + ' '
            + chunk['main_category'].fillna('').astype(str) + ' '
            + chunk['description'].fillna('').astype(str)
        ).str.strip().tolist()

        collection.add(
            ids=chunk['uniq_id'].tolist(),
            documents=search_texts,
            embeddings=embed_texts(search_texts),
            metadatas=[{'brand': brand,'category':category, 'price': price} for brand, category, price in zip(chunk['brand'], chunk['main_category'], chunk['discounted_price'])],
        )
        print(f"Indexed {min(start+batch_size, len(df))} / {len(df)} products")

# Cosine distance: 0 = identical, 1 = unrelated, 2 = opposite.
# Calibrated against this dataset: in-catalog queries score 0.29–0.40,
# out-of-catalog queries (e.g. smartphones in a fashion dataset) score 0.47+.
RELEVANCE_THRESHOLD = 0.43

def search(query, top_k=5):
    print(f"Searching for: {query}")
    collection = get_collection()
    q_vector = embed_texts([query])[0]
    results = collection.query(
        query_embeddings=[q_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    docs = results['documents'][0]
    metas = results['metadatas'][0]
    distances = results['distances'][0]

    # Drop results that are too far away — returning unrelated products is worse than returning none.
    filtered_docs, filtered_metas = [], []
    for doc, meta, dist in zip(docs, metas, distances):
        print(f"  distance={dist:.4f} category={meta.get('category','')} | {doc[:60]}")
        if dist <= RELEVANCE_THRESHOLD:
            filtered_docs.append(doc)
            filtered_metas.append(meta)
        else:
            print(f"    -> Skipped (above threshold {RELEVANCE_THRESHOLD})")

    return filtered_docs, filtered_metas

if __name__ == "__main__":
    #build_index()
    print("Indexing complete. You can now perform searches.")
    docs, metas = search("Looking for a budget smartphone with good camera quality.")
    for d in docs:
        print(f"Product Description: {d}")
        