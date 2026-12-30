import os
import re
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv
from groq import Groq
from langgraph.graph import StateGraph, END
from app.services.rag_service import search_tender_clauses

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

class AuditState(TypedDict):
    query: str
    retrieved_docs: List[Dict[str, Any]]
    audit_report: str
    has_citation: bool
    retries: int

def retrieve_node(state: AuditState):
    docs = search_tender_clauses(state["query"], top_k=10)
    return {"retrieved_docs": docs}

def audit_node(state: AuditState):
    context = "\n\n".join(
        [f"[Page {d['metadata']['page_number']}]: {d['text']}" for d in state["retrieved_docs"]]
    )
    prompt = f"""You are a strict Government Tender Compliance Auditor.
Using ONLY the context below, audit the query and answer strictly with:
- Status: PASS / FAIL / CONFLICT / MISSING
- Findings: Short factual explanation
- Citation: Always include exact [Page X] from the context for every fact.
If the context contains conflicting dates, amounts, or clauses for the same requirement, DO NOT pick just one. Mark Status as CONFLICT, list ALL values found, and cite every relevant [Page X].
If the answer is not in the context, say "MISSING - Not found in document."

Context:
{context}

Query: {state['query']}
"""
    if state.get("retries", 0) > 0:
        prompt += "\nIMPORTANT: Your previous draft missed [Page X] citations. You MUST include exact [Page X] citations now."

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return {"audit_report": response.choices[0].message.content}

def verify_node(state: AuditState):
    report = state["audit_report"]
    has_page = bool(re.search(r"\[page\s*\d+\]", report, re.IGNORECASE)) or "MISSING" in report.upper()
    return {
        "has_citation": has_page,
        "retries": state.get("retries", 0) + (0 if has_page else 1),
    }

def route_after_verify(state: AuditState):
    if state["has_citation"] or state["retries"] >= 2:
        return END
    return "audit_node"

# Build the LangGraph workflow
workflow = StateGraph(AuditState)
workflow.add_node("retrieve_node", retrieve_node)
workflow.add_node("audit_node", audit_node)
workflow.add_node("verify_node", verify_node)

workflow.set_entry_point("retrieve_node")
workflow.add_edge("retrieve_node", "audit_node")
workflow.add_edge("audit_node", "verify_node")
workflow.add_conditional_edges("verify_node", route_after_verify, {"audit_node": "audit_node", END: END})

compliance_graph = workflow.compile()

def run_compliance_audit(query: str):
    result = compliance_graph.invoke({
        "query": query,
        "retrieved_docs": [],
        "audit_report": "",
        "has_citation": False,
        "retries": 0,
    })
    return {
        "query": query,
        "report": result["audit_report"],
        "citation_verified": result["has_citation"],
        "retries": result["retries"],
        "sources": [
            {"page": d["metadata"]["page_number"], "file": d["metadata"]["filename"]}
            for d in result["retrieved_docs"]
        ],
    }