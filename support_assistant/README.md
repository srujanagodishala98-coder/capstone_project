# Zepto GenAI Service

This repository implements a complete Retrieval-Augmented Generation (RAG) pipeline for Zepto’s policy corpus. It runs fully offline in **mock mode** by default, with optional real LLM integration. The service embeds and indexes Zepto’s policy documents, routes queries via a LangGraph workflow, enforces structured JSON output, and serves responses through a FastAPI app.

---

## 📂 Document Corpus

Eight text files (`docs/doc_01.txt` … `docs/doc_08.txt`) form the knowledge base:

- doc_01 — Delivery Policy  
- doc_02 — Returns & Refunds  
- doc_03 — Membership Tiers  
- doc_04 — Order Tracking  
- doc_05 — Order Cancellation Policy  
- doc_06 — Damaged or Missing Items  
- doc_07 — Gift Cards  
- doc_08 — Customer Support Hours  

---

## 🧠 Embeddings & Indexing

- **Chunking:** Each document is treated as one chunk (sufficient given their short length).  
- **Embedding:** Generated locally with `sentence-transformers` (`all-MiniLM-L6-v2`).  
- **Indexing:** Stored in a ChromaDB collection named `zepto_policies`.  
- **Script:** `build_index.py` handles ingestion, embedding, and indexing.

---

## 📝 Structured Prompt Template (Optional MOCK_LLM=0)

The template follows the **role–context–task–format–length** skeleton:



Role: You are Zepto’s policy assistant.
Context: Use only the provided retrieved chunks from the Zepto corpus.
Task: Answer the user’s query grounded strictly in the context.
Format: Respond in JSON with fields { "answer": str, "sources": [list of doc IDs], "confidence": float }.
Length: Keep answers under 150 words.
Constraint: Do not answer using information not present in the provided context.

Few-shot example:
User: "What is Zepto’s delivery policy?"
Assistant: {
  "answer": "Zepto delivers essentials within 10–30 minutes depending on zone and order volume. Standard delivery is free above INR 149, otherwise INR 25. Priority delivery costs INR 15.",
  "sources": ["doc_01"],
  "confidence": 0.95
}


---

## 🔀 LangGraph Workflow

The graph has three nodes:

1. **classify_intent**  
   - Mock mode: keyword heuristic (delivery, return, refund, membership, tracking, cancel, gift card, support hours).  
   - Real mode: optional LLM classification.  

2. **retrieve_and_answer**  
   - Always retrieves top-3 chunks from ChromaDB.  
   - Mock mode: returns canned answer `"Based on the retrieved context: {snippet}"`.  
   - Real mode: prompts LLM with structured template.  

3. **direct_answer**  
   - Mock mode: returns fixed string `"I can only answer questions about Zepto policies right now."`.  
   - Real mode: prompts LLM directly.  

**Routing:** Conditional edge from `classify_intent` → `retrieve_and_answer` or `direct_answer`.

---

## 📊 JSON Output Schema

Enforced via Pydantic:

```json
{
  "answer": "...",
  "sources": ["doc_01"],
  "confidence": 1.0
}


