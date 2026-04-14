from pinecone import Pinecone, ServerlessSpec

import os
from dotenv import load_dotenv
from typing import List

# Load environment variables from .env file
load_dotenv()

# Initialize Pinecone client
pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
#index = pinecone_client.Index(os.getenv("PINECONE_INDEX_NAME"))

# Delete existing index (if it exists)
pinecone_client.delete_index("rag-ollama-index")
# Create new index
pinecone_client.create_index(
    name="rag-ollama-index",   # choose any name
    dimension=768,            # ✅ IMPORTANT (for Ollama)
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1"
    )
)

index = pinecone_client.Index("rag-ollama-index")

def search_in_pinecone(query_vector: List[float], top_k: int = 4, namespace: str = ""):
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        namespace=namespace
    )

    print(f"Found {len(results.matches)} matches for the query.")
    matched_chunks = []
    for match in results.matches:
        matched_chunks.append(match.metadata.get("text", ""))
    return matched_chunks

