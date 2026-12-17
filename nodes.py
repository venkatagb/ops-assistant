from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage, SystemMessage

from schema import AgentState, RouteDecision
from tools import create_ticket, lookup_tickets, search_knowledge_base

ROUTER_PROMPT = """You are the routing brain for an AI IT Support Assistant.
Analyze the full conversation history and extract structured fields.
Rules:
1. Retain previously shared employee_id, category, title, or description across turns.
2. Choose 'knowledge' for troubleshooting or how-to questions.
3. Choose 'lookup' when the user asks for ticket status or employee profile. A ticket_id alone is sufficient for ticket lookups; employee_id is optional. Only set intent='clarify' when neither employee_id nor ticket_id is available.
4. Choose 'create' ONLY when you have ALL of: employee_id, category, title, and description. If any of these 4 fields are missing, set intent='clarify' and write a concise question in missing_info_prompt.
5. Never invent employee IDs or ticket details.
"""

RESPONDER_PROMPT = """You are an AI IT Support Operations Assistant.
Generate a clear, helpful response grounded strictly in the tool output provided.
- Clearly distinguish retrieved facts ([KB:...], [EMPLOYEE], [TICKET:...], [CREATED], [DUPLICATE], [ERROR]) from general advice.
- Never invent ticket IDs or statuses.
"""


def conditional_router(state: AgentState, router_llm: Any) -> dict:
    """Classify the conversation and extract structured route fields."""
    decision: RouteDecision = router_llm.invoke(
        [SystemMessage(content=ROUTER_PROMPT), *state["messages"]]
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
    }


def knowledge_node(state: AgentState) -> dict:
    """Search the knowledge base using the latest user message."""
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if m.type == "human"), ""
    )
    kb_result = search_knowledge_base.invoke({"query": last_user_msg})
    return {"tool_output": kb_result}


def search_ticket_node(state: AgentState) -> dict:
    """Look up tickets and detect duplicates before ticket creation."""
    emp_id = state.get("employee_id") or ""
    # Ticket-ID lookup is global; create/lookup-by-employee stays scoped
    # to the employee and ignores any stale ticket_id from earlier turns.
    ticket_id = state.get("ticket_id") if state.get("intent") == "lookup" else None
    lookup_result = lookup_tickets.invoke(
        {"employee_id": emp_id or None, "ticket_id": ticket_id}
    )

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


def create_ticket_node(state: AgentState) -> dict:
    """Create a new ticket and combine its output with the lookup result."""
    creation_result = create_ticket.invoke(
        {
            "employee_id": state["employee_id"],
            "category": state["category"],
            "title": state["title"],
            "description": state["description"],
            "priority": state.get("priority", "Medium"),
        }
    )
    combined_output = f"{state.get('tool_output', '')}\n{creation_result}".strip()
    return {"tool_output": combined_output}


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
    reply = base_llm.invoke([context_msg, *state["messages"]])
    return {"messages": [reply]}


def route_after_router(
    state: AgentState,
) -> Literal["knowledge_node", "search_ticket_node", "respond_node"]:
    intent = state.get("intent")
    if intent == "knowledge":
        return "knowledge_node"
    if intent in {"lookup", "create"}:
        return "search_ticket_node"
    return "respond_node"


def route_after_ticket_search(
    state: AgentState,
) -> Literal["create_ticket_node", "respond_node"]:
    if state.get("intent") == "create" and not state.get("duplicate_found"):
        return "create_ticket_node"
    return "respond_node"
