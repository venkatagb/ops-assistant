from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, SystemMessage

from logger import get_logger
from schema import AgentState, RouteDecision
from tools import create_ticket, lookup_tickets, search_knowledge_base

llm_logger = get_logger("llm")
graph_logger = get_logger("graph")

# Prompt that tells the router LLM how to classify intent and extract fields.
ROUTER_PROMPT = """You are the routing brain for an AI IT Support Assistant.
Analyze the full conversation history and extract structured fields.
Rules:
1. Retain previously shared employee_id, category, title, or description across turns.
2. Choose 'knowledge' for troubleshooting or how-to questions.
3. Choose 'lookup' when the user asks for ticket status or employee profile. A ticket_id alone is sufficient for ticket lookups; employee_id is optional. Only set intent='clarify' when neither employee_id nor ticket_id is available.
4. Choose 'create' ONLY when you have ALL of: employee_id, category, title, and description. If any of these 4 fields are missing, set intent='clarify' and write a concise question in missing_info_prompt.
5. Never invent employee IDs or ticket details.
"""

# Prompt that tells the responder LLM to answer only from tool output.
RESPONDER_PROMPT = """You are an AI IT Support Operations Assistant.
Generate a clear, helpful response grounded strictly in the tool output provided.
- Clearly distinguish retrieved facts ([KB:...], [EMPLOYEE], [TICKET:...], [CREATED], [DUPLICATE], [ERROR]) from general advice.
- Never invent ticket IDs or statuses.
"""


# Pull input/output token counts from LangChain message metadata.
def extract_token_usage(message: Any) -> tuple[int, int]:
    """Read (input_tokens, output_tokens) from a LangChain message."""
    if message is None:
        return 0, 0

    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))
        return int(input_tokens or 0), int(output_tokens or 0)

    metadata = getattr(message, "response_metadata", None) or {}
    token_usage = metadata.get("token_usage") or metadata.get("usage") or {}
    if isinstance(token_usage, dict):
        return (
            int(token_usage.get("prompt_tokens", 0) or 0),
            int(token_usage.get("completion_tokens", 0) or 0),
        )
    return 0, 0


# Build a safe clarify state when the router LLM fails or returns bad data.
def _router_failure_result(
    state: AgentState,
    error_message: str,
    raw_message: Any = None,
) -> dict:
    llm_logger.warning("Router failure: %s", error_message)
    input_tokens, output_tokens = extract_token_usage(raw_message)
    return {
        "intent": "clarify",
        "employee_id": state.get("employee_id"),
        "ticket_id": None,
        "category": state.get("category"),
        "title": state.get("title"),
        "description": state.get("description"),
        "priority": state.get("priority", "Medium"),
        "duplicate_found": False,
        "tool_output": error_message,
        "missing_info_prompt": error_message,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


# Node 1: ask the router LLM for a typed RouteDecision and update graph state.
def conditional_router(state: AgentState, router_llm: Any) -> dict:
    """Classify the conversation and extract structured route fields."""
    llm_logger.debug("Router LLM call with %d message(s)", len(state["messages"]))
    try:
        raw_result = router_llm.invoke(
            [SystemMessage(content=ROUTER_PROMPT), *state["messages"]]
        )
    except Exception as exc:
        llm_logger.error("Router LLM call failed: %s: %s", type(exc).__name__, exc)
        llm_logger.debug("Router LLM failure details", exc_info=True)
        return _router_failure_result(
            state,
            f"[ERROR] AI routing service failed: {type(exc).__name__}: {exc}",
        )

    raw_message = None
    if isinstance(raw_result, dict) and "parsed" in raw_result:
        raw_message = raw_result.get("raw")
        decision = raw_result.get("parsed")
        if decision is None:
            return _router_failure_result(
                state,
                "[ERROR] AI routing service returned an invalid response. Please try again.",
                raw_message=raw_message,
            )
    else:
        decision = raw_result

    if not isinstance(decision, RouteDecision):
        return _router_failure_result(
            state,
            "[ERROR] AI routing service returned an invalid decision. Please try again.",
            raw_message=raw_message,
        )

    input_tokens, output_tokens = extract_token_usage(raw_message)
    llm_logger.info(
        "Router decision intent=%s employee_id=%s ticket_id=%s tokens=%d/%d",
        decision.intent,
        decision.employee_id,
        decision.ticket_id,
        input_tokens,
        output_tokens,
    )
    return {
        "intent": decision.intent,
        "employee_id": decision.employee_id or state.get("employee_id"),
        # Do not persist ticket_id across turns: a stale ID would override
        # a later employee-scoped lookup or create flow.
        "ticket_id": decision.ticket_id,
        "category": decision.category or state.get("category"),
        "title": decision.title or state.get("title"),
        "description": decision.description or state.get("description"),
        "priority": decision.priority or state.get("priority", "Medium"),
        "duplicate_found": False,
        "tool_output": "",
        "missing_info_prompt": decision.missing_info_prompt,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


# Node 2: call the knowledge-base search tool using the latest user message.
def knowledge_node(state: AgentState) -> dict:
    """Search the knowledge base using the latest user message."""
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if m.type == "human"), ""
    )
    try:
        kb_result = search_knowledge_base.invoke({"query": last_user_msg})
    except Exception as exc:
        graph_logger.error("Knowledge tool failed: %s: %s", type(exc).__name__, exc)
        graph_logger.debug("Knowledge tool failure details", exc_info=True)
        kb_result = f"[ERROR] Knowledge base tool failed: {type(exc).__name__}: {exc}"
    return {"tool_output": kb_result}


# Node 3: look up tickets and flag duplicates before a create action.
def search_ticket_node(state: AgentState) -> dict:
    """Look up tickets and detect duplicates before ticket creation."""
    emp_id = state.get("employee_id") or ""
    # Ticket-ID lookup is global; create/lookup-by-employee stays scoped
    # to the employee and ignores any stale ticket_id from earlier turns.
    ticket_id = state.get("ticket_id") if state.get("intent") == "lookup" else None
    try:
        lookup_result = lookup_tickets.invoke(
            {"employee_id": emp_id or None, "ticket_id": ticket_id}
        )
    except Exception as exc:
        graph_logger.error("Ticket lookup tool failed: %s: %s", type(exc).__name__, exc)
        graph_logger.debug("Ticket lookup tool failure details", exc_info=True)
        return {
            "duplicate_found": False,
            "tool_output": f"[ERROR] Ticket lookup tool failed: {type(exc).__name__}: {exc}",
        }

    # When creating a ticket, check if an active ticket already exists in the same category
    is_duplicate = False
    if state.get("intent") == "create" and state.get("category"):
        target_cat = f"Category: {state['category']}".lower()
        for line in lookup_result.splitlines():
            lower_line = line.lower()
            if (
                line.startswith("[TICKET:")
                and target_cat in lower_line
                and ("status: open" in lower_line or "status: in progress" in lower_line)
            ):
                is_duplicate = True
                lookup_result = (
                    f"[DUPLICATE] Active {state['category']} ticket already exists for {emp_id}:\n"
                    f"{line}\nNo new ticket created."
                )
                break

    return {
        "duplicate_found": is_duplicate,
        "tool_output": lookup_result,
    }


# Node 4: call the create-ticket tool and append its result to tool_output.
def create_ticket_node(state: AgentState) -> dict:
    """Create a new ticket and combine its output with the lookup result."""
    try:
        creation_result = create_ticket.invoke(
            {
                "employee_id": state["employee_id"],
                "category": state["category"],
                "title": state["title"],
                "description": state["description"],
                "priority": state.get("priority", "Medium"),
            }
        )
    except Exception as exc:
        graph_logger.error("Ticket creation tool failed: %s: %s", type(exc).__name__, exc)
        graph_logger.debug("Ticket creation tool failure details", exc_info=True)
        creation_result = f"[ERROR] Ticket creation tool failed: {type(exc).__name__}: {exc}"
    combined_output = f"{state.get('tool_output', '')}\n{creation_result}".strip()
    return {"tool_output": combined_output}


# Node 5: produce the final assistant reply and add responder token counts.
def respond_node(state: AgentState, base_llm: Any) -> dict:
    """Generate the final assistant reply grounded in tool output."""
    if state.get("intent") == "clarify" and state.get("missing_info_prompt"):
        return {"messages": [AIMessage(content=state["missing_info_prompt"])]}

    context_msg = SystemMessage(
        content=(
            f"{RESPONDER_PROMPT}\n\n"
            f"--- RETRIEVED TOOL OUTPUT ---\n{state.get('tool_output', 'No tool executed.')}"
        )
    )
    llm_logger.debug("Responder LLM call with %d message(s)", len(state["messages"]))
    try:
        reply = base_llm.invoke([context_msg, *state["messages"]])
    except Exception as exc:
        llm_logger.error("Responder LLM call failed: %s: %s", type(exc).__name__, exc)
        llm_logger.debug("Responder LLM failure details", exc_info=True)
        return {
            "messages": [
                AIMessage(
                    content=(
                        f"[ERROR] AI response service failed: {type(exc).__name__}: {exc}. "
                        "Please try again."
                    )
                )
            ]
        }

    input_tokens, output_tokens = extract_token_usage(reply)
    llm_logger.info(
        "Responder LLM reply tokens=%d/%d total=%d/%d",
        input_tokens,
        output_tokens,
        int(state.get("input_tokens", 0) or 0) + input_tokens,
        int(state.get("output_tokens", 0) or 0) + output_tokens,
    )
    return {
        "messages": [reply],
        "input_tokens": int(state.get("input_tokens", 0) or 0) + input_tokens,
        "output_tokens": int(state.get("output_tokens", 0) or 0) + output_tokens,
    }


# Conditional edge: choose the next node based on the router's intent.
def route_after_router(
    state: AgentState,
) -> Literal["knowledge_node", "search_ticket_node", "respond_node"]:
    intent = state.get("intent")
    if intent == "knowledge":
        graph_logger.debug("Route intent=%s -> knowledge_node", intent)
        return "knowledge_node"
    if intent in {"lookup", "create"}:
        graph_logger.debug("Route intent=%s -> search_ticket_node", intent)
        return "search_ticket_node"
    graph_logger.debug("Route intent=%s -> respond_node", intent)
    return "respond_node"


# Conditional edge: create a ticket only when intent is create and no duplicate exists.
def route_after_ticket_search(
    state: AgentState,
) -> Literal["create_ticket_node", "respond_node"]:
    if state.get("intent") == "create" and not state.get("duplicate_found"):
        graph_logger.debug("Route after ticket search -> create_ticket_node")
        return "create_ticket_node"
    graph_logger.debug("Route after ticket search -> respond_node")
    return "respond_node"
