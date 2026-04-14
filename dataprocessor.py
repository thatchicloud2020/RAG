from pdfreader import read_pdf
from chunker import chunk_pages
from embedder import embed_chunks
from vectorstore import store_in_pinecone
import os
from typing import List

pdf_path ="C:/Users/Shankar/ai-agent-project/resources/Sample_HR_Leave_Policy.pdf"
def run():
    # Read HR Policy PDF and extract text
    pages = read_pdf(pdf_path)
   
   # print(f"Extracted {len(pages)} pages Text from PDF.")
   # print(pages[0] if pages else "No text extracted.")  # Print the text of the first page for verification

    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=150)
   # print(f"Total Chunks Created: {len(chunks)}")
   # print(chunks[0] if chunks else "No chunks created.")  # Print the first chunk for verification


    embedded_chunks = embed_chunks(chunks)
  #  print(f"Total Embeddings Created: {len(embedded_chunks)}")
  #  print(embedded_chunks[0] if embedded_chunks else "No embeddings created.")  # Print the first embedding for verification


    store_in_pinecone(chunks, embedded_chunks, namespace="")

if __name__ == "__main__":
    run()