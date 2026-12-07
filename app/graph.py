
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END

from app.observability import trace
from app.aws import embed, answer
from app.vector import search
from app.config import settings
from app.guardrails import check_input, check_output


# ---------------------------------------------------------
# 1. GRAPH STATE
# ---------------------------------------------------------

class State(TypedDict, total=False):
    question: str
    principal: Any
    passages: list
    answer: str
    sources: list
    status: str
    history: list


# ---------------------------------------------------------
# 2. INPUT GUARDRAIL NODE
# ---------------------------------------------------------

@trace("guard")
def guard(s: State) -> dict:

    question = check_input(s["question"])

    return {
        "question": question
    }


# ---------------------------------------------------------
# 3. RETRIEVAL NODE
# ---------------------------------------------------------

@trace("retrieve")
def retrieve(s: State) -> dict:

    principal = s["principal"]

    print("STATE TYPE:", type(s))
    print("HISTORY IN STATE:", s.get("history"))
    print("HISTORY TYPE:", type(s.get("history")))

    # Extract previous user questions from conversation history
    prior_questions = [
        m["content"]
        for m in s.get("history", [])
        if m.get("role") == "user"
    ]

    # Add previous question for contextual follow-up retrieval
    if prior_questions:
        query = (
            prior_questions[-1]
            + "\nFollow-up: "
            + s["question"]
        )
    else:
        query = s["question"]

    # Generate embedding and retrieve authorized documents
    hits = search(
        principal.tenant,
        embed(query),
        principal.groups,
        principal.subject
    )

    # Filter results using minimum relevance threshold
    hits = [
        h for h in hits
        if h["score"] >= settings().min_relevance
    ]

    # Prepare source references for frontend
    sources = [
        {
            "index": i + 1,
            "document_id": h["metadata"].get("document_id", ""),
            "title": h["metadata"].get("title", ""),
            "page": h["metadata"].get("page", 1),
            "excerpt": h["metadata"].get("text", "")[:320]
        }
        for i, h in enumerate(hits)
    ]

    return {
        "passages": hits,
        "sources": sources
    }


# ---------------------------------------------------------
# 4. CONDITIONAL ROUTING
# ---------------------------------------------------------

@trace("route")
def route(s: State) -> str:

    if s.get("passages"):
        return "generate"

    return "no_evidence"


# ---------------------------------------------------------
# 5. NO EVIDENCE NODE
# ---------------------------------------------------------

@trace("no_evidence")
def no_evidence(s: State) -> dict:

    return {
        "answer": (
            "I could not find supporting evidence in "
            "documents you are authorized to access."
        ),
        "status": "no_evidence"
    }


# ---------------------------------------------------------
# 6. GENERATION NODE
# ---------------------------------------------------------

@trace("generate")
def generate(s: State) -> dict:

    # Combine retrieved passages into evidence context
    evidence = "\n\n".join(
        (
            f'[{i + 1}] '
            f'{h["metadata"].get("title", "Document")}, '
            f'page {h["metadata"].get("page", 1)}: '
            f'{h["metadata"].get("text", "")}'
        )
        for i, h in enumerate(s["passages"])
    )

    # Generate answer using LLM
    response = answer(
        s["question"],
        evidence,
        s.get("history", [])
    )

    return {
        "answer": response,
        "status": "answered"
    }


# ---------------------------------------------------------
# 7. OUTPUT GUARDRAIL NODE
# ---------------------------------------------------------

@trace("validate")
def validate(s: State) -> dict:

    safe_answer = check_output(s["answer"])

    return {
        "answer": safe_answer
    }


# ---------------------------------------------------------
# 8. BUILD LANGGRAPH WORKFLOW
# ---------------------------------------------------------

def make_graph():

    graph = StateGraph(State)

    # Register nodes
    graph.add_node("guard", guard)
    graph.add_node("retrieve", retrieve)
    graph.add_node("no_evidence", no_evidence)
    graph.add_node("generate", generate)
    graph.add_node("validate", validate)

    # Define entry point
    graph.add_edge(START, "guard")

    # Input validation -> Retrieval
    graph.add_edge("guard", "retrieve")

    # Conditional routing after retrieval
    graph.add_conditional_edges(
        "retrieve",
        route,
        {
            "generate": "generate",
            "no_evidence": "no_evidence"
        }
    )

    # Generation -> Output validation
    graph.add_edge("generate", "validate")

    # No evidence -> Output validation
    graph.add_edge("no_evidence", "validate")

    # Final node
    graph.add_edge("validate", END)

    return graph.compile()


# ---------------------------------------------------------
# 9. COMPILE GRAPH
# ---------------------------------------------------------

graph = make_graph()


# ---------------------------------------------------------
# 10. MAIN CHAT FUNCTION
# ---------------------------------------------------------

@trace("chat")
def chat(
    principal: Any,
    question: str,
    history: list | None = None
) -> dict:

    # Initial graph state
    initial_state = {
        "principal": principal,
        "question": question,
        "history": history or []
    }

    # Execute LangGraph workflow
    result = graph.invoke(initial_state)

    # Return final response
    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "status": result.get("status", "answered")
    }
