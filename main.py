from fastapi import FastAPI
from pydantic import BaseModel
from rag import load_collection, ask_question

app = FastAPI()

collection, model, genai_client = load_collection()

class AskRequest(BaseModel):
    question:str

@app.post("/ask")
def ask(request:AskRequest):
    return ask_question(request.question, collection, model, genai_client)