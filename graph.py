from __future__ import annotations

from functools import partial

from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from config import AppConfig, load_config
from nodes import (
    conditional_router,
    create_ticket_node,
    knowledge_node,
    respond_node,
    route_after_router,
    route_after_ticket_search,
    search_ticket_node,
)
from schema import AgentState, RouteDecision


# Create the responder LLM and the structured-output router LLM from config.
def _build_llms(config: AppConfig, model_name: str | None = None):
    model = model_name or config.model.name
    common = {"model": model, "max_tokens": config.model.max_tokens}
    base_llm = ChatOpenAI(temperature=config.model.temperature, **common)
    router_llm = ChatOpenAI(
        temperature=config.router.temperature, **common
    ).with_structured_output(RouteDecision, include_raw=True)
    return base_llm, router_llm


# Assemble all nodes/edges and compile the graph with in-memory chat checkpoints.
def build_agent(config: AppConfig | None = None, model_name: str | None = None):
    """Build and compile the explicit LangGraph workflow."""
    config = config or load_config()
    base_llm, router_llm = _build_llms(config, model_name=model_name)

    # Register every workflow node; partial() binds each node's LLM dependency.
    builder = StateGraph(AgentState)
    builder.add_node("conditional_router", partial(conditional_router, router_llm=router_llm))
    builder.add_node("knowledge_node", knowledge_node)
    builder.add_node("search_ticket_node", search_ticket_node)
    builder.add_node("create_ticket_node", create_ticket_node)
    builder.add_node("respond_node", partial(respond_node, base_llm=base_llm))

    # Connect nodes: START -> router -> tool paths -> responder -> END.
    builder.add_edge(START, "conditional_router")
    builder.add_conditional_edges(
        "conditional_router",
        route_after_router,
        {
            "knowledge_node": "knowledge_node",
            "search_ticket_node": "search_ticket_node",
            "respond_node": "respond_node",
        },
    )
    builder.add_edge("knowledge_node", "respond_node")
    builder.add_conditional_edges(
        "search_ticket_node",
        route_after_ticket_search,
        {
            "create_ticket_node": "create_ticket_node",
            "respond_node": "respond_node",
        },
    )
    builder.add_edge("create_ticket_node", "respond_node")
    builder.add_edge("respond_node", END)

    # MemorySaver keeps per-thread conversation state between Streamlit turns.
    return builder.compile(checkpointer=MemorySaver())
