from sentence_transformers import SentenceTransformer
import chromadb
from google.genai import types
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

# === config (from .env) ====
GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")
CHROMA_DB_PATH=os.getenv("CHROMA_DB_PATH", "./chroma_db")
PDF_PATH=os.getenv("PDF_PATH", "policy.pdf")
MODEL_NAME=os.getenv("MODEL_NAME","gemini-3.5-flash-lite" )

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")


TOP_K = 3

def load_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = client.get_collection("policy_docs")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    genai_client = genai.Client(
        api_key= GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=30000)
    )
    return collection, model, genai_client

def ask_question(question, collection, model, genai_client):
    question_embedding= model.encode([question]).tolist()
    results = collection.query(query_embeddings= question_embedding, n_results=TOP_K)
    
    context = "\n\n".join(results["documents"][0])
    prompt = f"""Answer the question based ONLY on the following materials.
    If the answer is not in the materials, say "Not found in the documents."
    
    Materials:
    {context}
    
    Question:{question}
    """
    
    response = genai_client.models.generate_content(
        model=MODEL_NAME,
        contents= prompt
    )
    
    return {
        "answer": response.text,
        "sources": results["documents"][0]
    }