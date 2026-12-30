import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="GovTender Compliance Copilot", page_icon="📄", layout="wide")
st.title("📄 GovTender Compliance Copilot")
st.caption("Agentic RAG Auditor powered by FastAPI, ChromaDB, LangGraph & Groq")

# Sidebar: PDF Upload
with st.sidebar:
    st.header("1. Upload Tender PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])
    if uploaded_file and st.button("Index PDF", type="primary"):
        with st.spinner("Chunking & indexing to ChromaDB..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
            res = requests.post(f"{API_URL}/upload-tender", files=files)
            if res.status_code == 200:
                data = res.json()
                st.success(f"Done! Status: {data.get('cache_status')}")
                if "chunks_indexed" in data:
                    st.info(f"Chunks indexed: {data['chunks_indexed']}")
            else:
                st.error(f"Upload failed: {res.text}")

# Main Area: Compliance Audit
st.header("2. Run Compliance Audit")
query = st.text_input(
    "Enter a compliance rule or question:",
    placeholder="e.g., What is the minimum eligibility or turnover requirement?"
)

if st.button("Audit Document") and query:
    with st.spinner("Running LangGraph agent audit..."):
        res = requests.get(f"{API_URL}/audit", params={"query": query})
        if res.status_code == 200:
            data = res.json()
            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Audit Report")
                st.markdown(data["report"])
            with col2:
                st.subheader("Verification Metadata")
                st.metric("Citation Verified", "✅ Yes" if data["citation_verified"] else "❌ No")
                st.metric("Agent Retries", data["retries"])
                st.write("**Retrieved Sources:**")
                for s in data["sources"]:
                    st.caption(f"• {s['file']} — Page {s['page']}")
        else:
            st.error(f"Audit failed: {res.text}")