from typing import List, Tuple

def chunk_pages(pages: List[str], chunk_size: int = 500, chunk_overlap: int = 150) -> List[str]:
     chunks: List[str] = []
    
     full_text = " ".join(pages)
     text_length = len(full_text)
    
     if text_length == 0:
        return chunks
    
     start = 0
     while start < text_length:
        # Calculate end position
        end = min(start + chunk_size, text_length)

        # Extract chunk
        chunk = full_text[start:end].strip()
        if chunk:  # Only add non-empty chunks
            chunks.append(chunk)

        # If this was the last chunk (we reached the end), break
        if end >= text_length:
            break
        
        # Calculate next starting position
        start = end - chunk_overlap
    
     return chunks


    
#Below code for interview purpose  
# Fixed + Overlap (Using LangChain)
from langchain.text_splitter import CharacterTextSplitter

text = "Your large document text goes here..."
splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_text(text)
print(chunks[:2])


#Recursive Chunking (Best Practice ✅)
from langchain.text_splitter import RecursiveCharacterTextSplitter

text = "Your large document text goes here..."
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " "]
)
chunks = splitter.split_text(text)
print(chunks[:2])

#👉 This tries:

#Paragraph split first
#Then sentence
#Then word

#Semantic Chunking (Advanced)
from langchain.text_splitter import SemanticChunker
from langchain.embeddings import OpenAIEmbeddings

text = "Your large document text goes here..."
embeddings = OpenAIEmbeddings()
splitter = SemanticChunker(embeddings)
chunks = splitter.split_text(text)
print(chunks[:2])