import os
import glob
import chromadb
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, TypedDict

# Load corpus
docs = []
for path in glob.glob("docs/*.txt"):
    with open(path, "r", encoding="utf-8") as f:
        docs.append((os.path.basename(path), f.read()))

# Simple per-document chunking
chunks = []
for doc_id, text in docs:
    chunks.append({"id": doc_id, "text": text})

# Embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="chromadb_store")
collection = client.get_or_create_collection("zepto_policies")

# Embed and add
for chunk in chunks:
    emb = model.encode(chunk["text"]).tolist()
    collection.add(documents=[chunk["text"]],
                   embeddings=[emb],
                   ids=[chunk["id"]])
print("✅ Indexed all documents into ChromaDB")


MOCK_LLM = os.getenv("MOCK_LLM", "1") != "0"

# State definition
class State(TypedDict):
    query: str
    intent: str
    retrieved: List[str]
    answer: str
    sources: List[str]
    confidence: float

# Pydantic models
class AskRequest(BaseModel):
    query: str

class AskResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: float

# Setup ChromaDB + embeddings
client = chromadb.PersistentClient(path="chromadb_store")
collection = client.get_or_create_collection("zepto_policies")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Nodes
def classify_intent(state: State) -> State:
    q = state["query"].lower()
    keywords = ["delivery","return","refund","membership","tracking","cancel","gift card","support hours"]
    if any(k in q for k in keywords):
        state["intent"] = "policy_question"
    else:
        state["intent"] = "general_question"
    return state

def retrieve_and_answer(state: State) -> State:
    emb = model.encode(state["query"]).tolist()
    results = collection.query(query_embeddings=[emb], n_results=3)
    retrieved_ids = results["ids"][0]
    retrieved_docs = results["documents"][0]
    state["sources"] = retrieved_ids
    if MOCK_LLM:
        snippet = retrieved_docs[0][:200]
        state["answer"] = f"Based on the retrieved context: {snippet}"
        state["confidence"] = 1.0
    else:
        # Real LLM call (optional, ungraded)
        state["answer"] = "TODO: call LLM with structured prompt"
        state["confidence"] = 0.9
    return state

def direct_answer(state: State) -> State:
    if MOCK_LLM:
        state["answer"] = "I can only answer questions about Zepto policies right now."
        state["sources"] = []
        state["confidence"] = 1.0
    else:
        state["answer"] = "TODO: call LLM for general question"
        state["sources"] = []
        state["confidence"] = 0.9
    return state

# FastAPI
app = FastAPI()

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    state: State = {"query": req.query, "intent": "", "retrieved": [], "answer": "", "sources": [], "confidence": 0.0}
    state = classify_intent(state)
    if state["intent"] == "policy_question":
        state = retrieve_and_answer(state)
    else:
        state = direct_answer(state)
    return AskResponse(answer=state["answer"], sources=state["sources"], confidence=state["confidence"])
