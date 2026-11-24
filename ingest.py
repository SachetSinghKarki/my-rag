import os 
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

CHROMA_DB_PATH=os.getenv("CHROMA_DB_PATH", "./chroma_db")
PDF_PATH=os.getenv("PDF_PATH", "policy.pdf")
CHUNK_SIZE= 500 
CHUNK_OVERLAP = 100

client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

try:
    collection = client.get_collection("policy_docs")
    print("Collection already exists. Skipping ingestion.")
except Exception:
    print("Building Collection...")
    reader = PdfReader(PDF_PATH)
    full_text = "\n".join([page.extract_text() for page in reader.pages])
    
    chunks = []
    start = 0
    while start < len(full_text):
        end = start + CHUNK_SIZE
        chunks.append(full_text[start:end])
        start+= (CHUNK_SIZE-CHUNK_OVERLAP)
        
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks).tolist()
    
    collection = client.create_collection("policy_docs")
    collection.add(
        documents = chunks,
        embeddings= embeddings,
        ids=[str(i) for i in range(len(chunks))]
    )
    print(f"Ingested {len(chunks)} chunks.")
    