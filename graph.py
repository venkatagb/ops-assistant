from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from tools import create_ticket, lookup_tickets, search_knowledge_base


# --- 1. Structured Output Schema for the Router ---
class RouteDecision(BaseModel):
    intent: Literal["knowledge", "lookup", "create", "clarify"] = Field(
        description=(
            "'knowledge' for how-to/troubleshooting questions; "
            "'lookup' to check existing ticket status or employee profile; "
            "'create' to open a new support ticket; "
            "'clarify' for greetings or when required ticket fields are missing."
        )
    )
    employee_id: Optional[str] = Field(
        default=None, description="Employee ID if mentioned in current or prior turns (e.g., EMP1024)."
    )
    ticket_id: Optional[str] = Field(
        default=None, description="Specific ticket ID if mentioned (e.g., INC-2001)."
    )
    category: Optional[Literal["VPN", "Hardware", "Identity", "Software", "Other"]] = Field(
        default=None, description="IT issue category."
    )
    title: Optional[str] = Field(
        default=None, description="Short issue title (at least 4 characters) if creating a ticket."
    )
    description: Optional[str] = Field(
        default=None, description="Detailed issue description (at least 8 characters) if creating a ticket."
    )
    priority: Literal["Low", "Medium", "High"] = Field(
        default="Medium", description="Ticket priority."
    )
    missing_info_prompt: Optional[str] = Field(
        default=None,
        description="If intent is 'clarify', concise follow-up question asking for missing employee_id, category, title, or description.",
    )


# --- 2. Explicit Graph State ---
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: str
    employee_id: Optional[str]
    ticket_id: Optional[str]
    category: Optional[str]
    title: Optional[str]
    description: Optional[str]
    priority: str
    duplicate_found: bool
    tool_output: str
    missing_info_prompt: Optional[str]


ROUTER_PROMPT = """You are the routing brain for an AI IT Support Assistant.
Analyze the full conversation history and extract structured fields.
Rules:
1. Retain previously shared employee_id, category, title, or description across turns.
2. Choose 'knowledge' for troubleshooting or how-to questions.
3. Choose 'lookup' when the user asks for ticket status (requires employee_id; if missing, set intent='clarify').
4. Choose 'create' ONLY when you have ALL of: employee_id, category, title, and description. If any of these 4 fields are missing, set intent='clarify' and write a concise question in missing_info_prompt.
5. Never invent employee IDs or ticket details.
"""

RESPONDER_PROMPT = """You are an AI IT Support Operations Assistant.
Generate a clear, helpful response grounded strictly in the tool output provided.
- Clearly distinguish retrieved facts ([KB:...], [EMPLOYEE], [TICKET:...], [CREATED], [DUPLICATE], [ERROR]) from general advice.
- Never invent ticket IDs or statuses.
"""


def build_agent(model_name: str = "gpt-4o-mini"):
    base_llm = ChatOpenAI(model=model_name, temperature=0)
    router_llm = base_llm.with_structured_output(RouteDecision)

    # --- Node 1: Conditional Router ---
    def conditional_router(state: AgentState) -> dict:
        decision: RouteDecision = router_llm.invoke(
            [SystemMessage(content=ROUTER_PROMPT), *state["messages"]]
        )
        return {
            "intent": decision.intent,
            "employee_id": decision.employee_id or state.get("employee_id"),
            "ticket_id": decision.ticket_id or state.get("ticket_id"),
            "category": decision.category or state.get("category"),
            "title": decision.title or state.get("title"),
            "description": decision.description or state.get("description"),
            "priority": decision.priority or state.get("priority", "Medium"),
            "duplicate_found": False,
            "tool_output": "",
            "missing_info_prompt": decision.missing_info_prompt,
        }

    # --- Node 2: Knowledge Base Search ---
    def knowledge_node(state: AgentState) -> dict:
        last_user_msg = next(
            (m.content for m in reversed(state["messages"]) if m.type == "human"), ""
        )
        kb_result = search_knowledge_base.invoke({"query": last_user_msg})
        return {"tool_output": kb_result}

    # --- Node 3: Search / Validate Existing Tickets ---
    def search_ticket_node(state: AgentState) -> dict:
        emp_id = state.get("employee_id") or ""
        lookup_result = lookup_tickets.invoke(
            {"employee_id": emp_id, "ticket_id": state.get("ticket_id")}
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

    # --- Node 4: Create Ticket ---
    def create_ticket_node(state: AgentState) -> dict:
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

    # --- Node 5: Final Response Generator ---
    def respond_node(state: AgentState) -> dict:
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

    # --- Routing Functions ---
    def route_after_router(
        state: AgentState,
    ) -> Literal["knowledge_node", "search_ticket_node", "respond_node"]:
        intent = state.get("intent")
        if intent == "knowledge":
            return "knowledge_node"
        if intent in {"lookup", "create"}:
            # Both 'lookup' and 'create' enter search_ticket_node first
            return "search_ticket_node"
        return "respond_node"

    def route_after_ticket_search(
        state: AgentState,
    ) -> Literal["create_ticket_node", "respond_node"]:
        if state.get("intent") == "create" and not state.get("duplicate_found"):
            return "create_ticket_node"
        return "respond_node"

    # --- Assemble Graph ---
    builder = StateGraph(AgentState)
    builder.add_node("conditional_router", conditional_router)
    builder.add_node("knowledge_node", knowledge_node)
    builder.add_node("search_ticket_node", search_ticket_node)
    builder.add_node("create_ticket_node", create_ticket_node)
    builder.add_node("respond_node", respond_node)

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

    return builder.compile(checkpointer=MemorySaver())
