# GovTender Compliance Copilot

An agentic RAG backend that audits government tender PDFs and flags conflicting clauses with exact `[Page X]` citations.

## Tech Stack
Python, FastAPI, LangGraph, ChromaDB, Sentence-Transformers, Groq API, Redis, Docker

## How to Run
1. Add `GROQ_API_KEY=your_key` in a `.env` file.
2. Run: `docker compose up --build -d`
3. Open `http://localhost:8001/docs`