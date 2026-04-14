from openai import OpenAI
from dotenv import load_dotenv
import os
import ollama

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

#. GPT-4o / GPT-4.1 (OpenAI) – For the best quality answers, especially for complex queries. Use for critical applications where accuracy is paramount.

def query_llm_with_contextOenAI(query: str, context: str):
    system_content = """You are a helpful assistant for answering user queries based on provided context. 
    use the context to provide accurate and relevant answers. Do not make assumptions beyond the context provided.
    If the context does not contain enough information to answer the query, 
    let the user know that you cannot provide an answer based on the given context.
    """
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user", "content": f"Query: {query}\n\nContext:\n{context}"}
        ],
        temperature=0.4
    )
    return response.choices[0].message.content



def query_llm_with_context(query: str, context: str):
      system_content = """You are a helpful assistant for answering user queries based on provided context. 
      Use the context to provide accurate and relevant answers. Do not make assumptions beyond the context provided.
      If the context does not contain enough information to answer the query, 
      say that you cannot provide an answer based on the given context.
      """

      response = ollama.chat(
        model="llama3",   # or "mistral"
        messages=[
            {"role": "system", "content": system_content},
            {"role": "user", "content": f"Query: {query}\n\nContext:\n{context}"}
        ],
        options={
            "temperature": 0.4
        }
    )

      return response["message"]["content"]