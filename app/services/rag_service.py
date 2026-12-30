import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions

chroma_client = chromadb.PersistentClient(path="data/chroma_db")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = chroma_client.get_or_create_collection(
    name="gov_tenders",
    embedding_function=sentence_transformer_ef
)

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += chunk_size - overlap
    return chunks

def index_pdf_to_vector_db(pdf_path: str, file_hash: str, filename: str) -> int:
    doc = fitz.open(pdf_path)
    documents, metadatas, ids = [], [], []
    for page_num in range(len(doc)):
        page_text = doc[page_num].get_text("text").strip()
        if not page_text:
            continue
        for idx, chunk in enumerate(chunk_text(page_text)):
            documents.append(chunk)
            metadatas.append({"filename": filename, "file_hash": file_hash, "page_number": page_num + 1})
            ids.append(f"{file_hash[:12]}_p{page_num+1}_c{idx}")
    if documents:
        collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
    return len(documents)

def search_tender_clauses(query: str, top_k: int = 10):
    results = collection.query(query_texts=[query], n_results=max(top_k * 3, 25))
    seen_pages = set()
    unique_results = []

    for i in range(len(results["documents"][0])):
        meta = results["metadatas"][0][i]
        key = (meta.get("file_hash"), meta.get("page_number"))
        if key in seen_pages:
            continue
        seen_pages.add(key)
        unique_results.append({
            "text": results["documents"][0][i],
            "metadata": meta,
            "distance": round(results["distances"][0][i], 4)
        })
        if len(unique_results) >= top_k:
            break

    return unique_results