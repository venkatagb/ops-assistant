"""Data shapes used by the agent and the Streamlit user interface.

A "schema" simply describes what fields a piece of data should have.
Keeping these definitions in one file makes the rest of the code easier to follow.
"""

from __future__ import annotations

import uuid
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """What the router LLM must return for every user message.

    The LLM fills in these fields so the rest of the app knows what the user wants.
    """

    intent: Literal["knowledge", "lookup", "create", "clarify"] = Field(
        description=(
            "'knowledge' for how-to/troubleshooting questions; "
            "'lookup' to check existing ticket status or employee profile; "
            "'create' to open a new support ticket; "
            "'clarify' for greetings or when required ticket fields are missing."
        )
    )
    employee_id: Optional[str] = Field(
        default=None,
        description="Employee ID if mentioned in current or prior turns (e.g., EMP1024).",
    )
    ticket_id: Optional[str] = Field(
        default=None,
        description="Specific ticket ID if mentioned (e.g., INC-2001).",
    )
    category: Optional[Literal["VPN", "Hardware", "Identity", "Software", "Other"]] = Field(
        default=None,
        description="IT issue category.",
    )
    title: Optional[str] = Field(
        default=None,
        description="Short issue title (at least 4 characters) if creating a ticket.",
    )
    description: Optional[str] = Field(
        default=None,
        description="Detailed issue description (at least 8 characters) if creating a ticket.",
    )
    priority: Literal["Low", "Medium", "High"] = Field(
        default="Medium",
        description="Ticket priority.",
    )
    missing_info_prompt: Optional[str] = Field(
        default=None,
        description=(
            "If intent is 'clarify', concise follow-up question asking for missing "
            "employee_id, category, title, or description."
        ),
    )


class AgentState(TypedDict):
    """Shared memory passed between LangGraph nodes during one turn.

    Each node reads what it needs from this dictionary and returns updates to it.
    """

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
    input_tokens: int
    output_tokens: int


class ChatMessage(BaseModel):
    """One message shown in the Streamlit chat window.

    Assistant messages also store the token counters and estimated cost for that query.
    """

    role: Literal["user", "assistant"]
    content: str
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


class TicketDraft(BaseModel):
    """Values used to pre-fill the Streamlit ticket creation form."""

    employee_id: str = ""
    category: str = "VPN"
    title: str = ""
    description: str = ""
    priority: str = "Medium"


class SessionMemory(BaseModel):
    """Everything the Streamlit UI remembers for one browser session."""

    thread_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    ui_messages: list[ChatMessage] = Field(default_factory=list)
    tool_logs: list[str] = Field(default_factory=list)
    show_ticket_form: bool = False
    ticket_draft: TicketDraft = Field(default_factory=TicketDraft)
