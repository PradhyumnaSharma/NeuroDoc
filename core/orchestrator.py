from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from agents.retriever_agent import retrieve_chunks
from agents.grader_agent import grade_chunks
from agents.generator_agent import generate_answer
from core.memory import SimpleMemory, get_formatted_history
from core.logger import get_logger

logger = get_logger("orchestrator")

# Greeting patterns that should skip the full RAG pipeline
_GREETINGS = {"hi", "hii", "hiii", "hello", "hey", "howdy", "sup", "yo", "greetings", "good morning", "good afternoon", "good evening"}

def _is_greeting(text: str) -> bool:
    return text.strip().lower().rstrip("!.?,") in _GREETINGS


class GraphState(TypedDict):
    """Represents the state of our LangGraph pipeline."""
    query: str
    vectorstores: List[InMemoryVectorStore]
    memory: SimpleMemory
    chunks: List[Document]
    filtered_chunks: List[Document]
    callbacks: list
    answer: str
    skip_rag: bool          # True when query is a greeting / chitchat


# ── Nodes ──────────────────────────────────────────────────────────────────────

def routing_node(state: GraphState) -> dict:
    """Determines whether to run the full RAG pipeline or short-circuit."""
    query = state["query"]
    skip = _is_greeting(query)
    logger.info(f"Routing — query='{query[:60]}', skip_rag={skip}")
    return {"skip_rag": skip, "chunks": [], "filtered_chunks": []}


def retrieve_node(state: GraphState) -> dict:
    """Retrieves documents from all uploaded vectorstores."""
    if state.get("skip_rag"):
        logger.info("Retrieve node skipped (greeting)")
        return {"chunks": []}
    logger.info("Retrieve node executing...")
    chunks = retrieve_chunks(state["query"], state["vectorstores"])
    return {"chunks": chunks}


def grade_node(state: GraphState) -> dict:
    """Grades each retrieved chunk for relevance."""
    if state.get("skip_rag"):
        logger.info("Grade node skipped (greeting)")
        return {"filtered_chunks": []}
    logger.info("Grade node executing...")
    filtered = grade_chunks(state["query"], state["chunks"])
    return {"filtered_chunks": filtered}


def generate_node(state: GraphState) -> dict:
    """Generates the final answer."""
    logger.info("Generate node executing...")
    query          = state["query"]
    filtered_chunks = state["filtered_chunks"]
    memory         = state["memory"]
    callbacks      = state.get("callbacks") or []

    chat_history = get_formatted_history(memory)

    try:
        answer = generate_answer(query, filtered_chunks, chat_history, callbacks)
    except Exception as e:
        logger.error(f"generate_node FAILED: {e}", exc_info=True)
        answer = f"⚠️ Generation failed. Error: {e}"

    memory.add_user_message(query)
    memory.add_ai_message(answer)
    logger.info("Generate node done")
    return {"answer": answer}


# ── Graph ──────────────────────────────────────────────────────────────────────

def build_orchestrator():
    """Builds and compiles the LangGraph state machine."""
    workflow = StateGraph(GraphState)

    workflow.add_node("route",    routing_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade",    grade_node)
    workflow.add_node("generate", generate_node)

    workflow.set_entry_point("route")
    workflow.add_edge("route",    "retrieve")
    workflow.add_edge("retrieve", "grade")
    workflow.add_edge("grade",    "generate")
    workflow.add_edge("generate", END)

    logger.info("Orchestrator compiled successfully")
    return workflow.compile()
