#from openai import OpenAI
from urllib import response
import ollama

import requests
from dotenv import load_dotenv
import os
from typing import List

# Load environment variables from .env file
load_dotenv()   
# Initialize OpenAI client
#client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
#EMBEDDING_MODEL = "text-embedding-3-small"  # 1536-dimension vectors

client = "http://localhost:11434/api/embeddings"
EMBEDDING_MODEL = "nomic-embed-text"



#OpenAI – text-embedding-3-large (1024-dimension vectors) – For smaller documents and faster processing.

def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """Embeds chunks using OpenAI's embedding model."""
    embeddings = []
    for chunk in chunks:
       # response = client.embeddings.create(
          response = requests.post(
            client,
            json={
                "model": EMBEDDING_MODEL,
                "prompt": chunk
            }
        )
          if response.status_code != 200:
            raise Exception(f"Ollama API error: {response.text}")

    data = response.json()
    #embeddings.append(response.data[0].embedding)
    embeddings.append(response.json()["embedding"]) 

    return embeddings


#for ollama embedding
def embed_User_query(query: str) -> List[float]:
      response = ollama.embeddings(
        model='nomic-embed-text',   # or 'mxbai-embed-large'
        prompt=query
    )
      return response['embedding']