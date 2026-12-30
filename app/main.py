import hashlib
import os
import json
import redis
from fastapi import FastAPI, UploadFile, File, HTTPException
from app.services.rag_service import index_pdf_to_vector_db, search_tender_clauses
from app.agents.compliance_agent import run_compliance_audit


REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
redis_client = redis.Redis(host=REDIS_HOST, port=6379, db=0, decode_responses=True)
app = FastAPI(title="GovTender Compliance Copilot")
INDEXED_FILES = {}

@app.get("/")
def health_check():
    return {"status": "online"}

@app.post("/upload-tender")
async def upload_tender(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    file_bytes = await file.read()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    if file_hash in INDEXED_FILES:
        return {"filename": file.filename, "cache_status": "DEDUPLICATED_HIT"}
    save_path = f"data/sample_pdfs/{file.filename}"
    with open(save_path, "wb") as f:
        f.write(file_bytes)
    total_chunks = index_pdf_to_vector_db(save_path, file_hash, file.filename)
    INDEXED_FILES[file_hash] = save_path
    return {"filename": file.filename, "cache_status": "NEW_INDEX", "chunks_indexed": total_chunks}

@app.get("/search")
def search_clauses(query: str, top_k: int = 8):
    return {"query": query, "matches": search_tender_clauses(query, top_k=top_k)}

@app.get("/audit")
def audit_tender(query: str):
    cache_key = f"audit:{query.strip().lower()}"

    # 1. Check Redis Cache
    try:
        cached = redis_client.get(cache_key)
        if cached:
            result = json.loads(cached)
            result["cache_hit"] = True
            return result
    except redis.ConnectionError:
        pass

    # 2. Cache Miss -> Run LangGraph Agent
    result = run_compliance_audit(query)
    result["cache_hit"] = False

    # 3. Save in Redis for 1 hour (3600 seconds)
    try:
        redis_client.setex(cache_key, 3600, json.dumps(result))
    except redis.ConnectionError:
        pass

    return result