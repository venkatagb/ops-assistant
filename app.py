from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from config import AppConfig, load_config
from graph import build_agent
from schema import ChatMessage, SessionMemory, TicketDraft

CATEGORIES = ["VPN", "Hardware", "Identity", "Software", "Other"]
PRIORITIES = ["Low", "Medium", "High"]
TICKET_TRIGGER_WORDS = ("ticket", "raise", "create", "incident", "log an issue", "report an issue")
FALLBACK_RESPONSE = "I couldn't generate a response."


def new_session_memory() -> SessionMemory:
    """Create a fresh Streamlit session memory object."""
    return SessionMemory()


def is_ticket_flow(user_text: str, graph_result: dict) -> bool:
    """Detect whether the current turn is part of a ticket creation flow."""
    intent = graph_result.get("intent")
    if intent == "create":
        # If create already completed (or was blocked as duplicate), close the form
        return False
    if intent == "clarify":
        # Check if user asked to create/raise a ticket OR router already extracted ticket fields
        has_ticket_keyword = any(w in user_text.lower() for w in TICKET_TRIGGER_WORDS)
        has_draft_fields = any(
            graph_result.get(k) for k in ("category", "title", "description")
        )
        return has_ticket_keyword or has_draft_fields
    return False


def build_log_entry(graph_result: dict) -> str:
    """Format a workflow execution log entry from graph state fields."""
    intent = graph_result.get("intent", "unknown")
    emp_id = graph_result.get("employee_id") or "N/A"
    dup = graph_result.get("duplicate_found", False)
    tool_out = graph_result.get("tool_output") or "(No external tool executed)"
    return (
        f"INTENT: {intent} | EMP: {emp_id} | DUPLICATE: {dup}\n"
        f"---\n{tool_out}"
    )


def build_ticket_draft(graph_result: dict) -> TicketDraft:
    """Build a validated UI ticket draft from router-extracted fields."""
    category = graph_result.get("category")
    priority = graph_result.get("priority")
    return TicketDraft(
        employee_id=graph_result.get("employee_id") or "",
        category=category if category in CATEGORIES else "VPN",
        title=graph_result.get("title") or "",
        description=graph_result.get("description") or "",
        priority=priority if priority in PRIORITIES else "Medium",
    )


def validate_ticket_form(
    employee_id: str,
    title: str,
    description: str,
    min_title_length: int = 4,
    min_description_length: int = 8,
) -> bool:
    """Validate required ticket form fields."""
    return bool(
        employee_id.strip()
        and len(title.strip()) >= min_title_length
        and len(description.strip()) >= min_description_length
    )


def format_ticket_submission(
    employee_id: str,
    category: str,
    priority: str,
    title: str,
    description: str,
) -> str:
    """Format ticket form values into a chat message for the graph."""
    return (
        f"Create a support ticket with these details:\n"
        f"- Employee ID: {employee_id.strip().upper()}\n"
        f"- Category: {category}\n"
        f"- Priority: {priority}\n"
        f"- Title: {title.strip()}\n"
        f"- Description: {description.strip()}"
    )


def extract_final_ai_message(messages: list) -> str:
    """Return the latest non-empty AI message content, or a fallback."""
    return next(
        (m.content for m in reversed(messages) if isinstance(m, AIMessage) and m.content),
        FALLBACK_RESPONSE,
    )


def init_session_state() -> None:
    """Initialize Streamlit memory and the compiled agent once per session."""
    if "memory" not in st.session_state:
        st.session_state.memory = new_session_memory()
    if "agent" not in st.session_state:
        st.session_state.agent = build_agent()


def _run_graph_turn(prompt_text: str) -> None:
    """Send a user message (from chat input or ticket form) through the LangGraph agent."""
    memory: SessionMemory = st.session_state.memory
    memory.ui_messages.append(ChatMessage(role="user", content=prompt_text))
    config = {"configurable": {"thread_id": memory.thread_id}}

    try:
        result = st.session_state.agent.invoke(
            {"messages": [HumanMessage(content=prompt_text)]},
            config=config,
        )

        memory.tool_logs.append(build_log_entry(result))

        if is_ticket_flow(prompt_text, result):
            memory.show_ticket_form = True
            memory.ticket_draft = build_ticket_draft(result)
        else:
            memory.show_ticket_form = False
            memory.ticket_draft = TicketDraft()

        final_ai = extract_final_ai_message(result.get("messages", []))

    except Exception as exc:
        final_ai = f"Workflow error: {exc}"
        memory.tool_logs.append(f"ERROR: {exc}")
        memory.show_ticket_form = False

    memory.ui_messages.append(ChatMessage(role="assistant", content=final_ai))


def main() -> None:
    load_dotenv()
    config: AppConfig = load_config()

    st.set_page_config(page_title="AI IT Support Assistant", page_icon="🛠️", layout="centered")
    st.title("AI IT Support Assistant")
    st.caption("LangGraph Explicit Workflow • Conditional Router • Ticket Validation • Knowledge Base")

    init_session_state()
    memory: SessionMemory = st.session_state.memory

    # --- Sidebar Controls & Execution Trace ---
    with st.sidebar:
        st.subheader("Controls")
        if st.button("Clear / Reset Conversation", use_container_width=True):
            st.session_state.memory = new_session_memory()
            st.rerun()

        st.subheader("Workflow & Tool Execution Logs")
        if memory.tool_logs:
            for log in reversed(memory.tool_logs[-config.app.max_log_entries :]):
                st.code(log, language="text")
        else:
            st.write("No workflow runs yet.")

    # --- Render Chat History ---
    for msg in memory.ui_messages:
        with st.chat_message(msg.role):
            st.markdown(msg.content)

    # --- Interactive Ticket Form (Shown when Create Flow Needs Details) ---
    if memory.show_ticket_form:
        draft = memory.ticket_draft
        with st.container(border=True):
            st.subheader("Raise IT Support Ticket")
            st.caption(
                "Complete the required details below so the assistant can validate "
                "duplicates and submit your ticket."
            )

            with st.form("ticket_creation_form", clear_on_submit=False):
                col1, col2, col3 = st.columns(3)
                with col1:
                    emp_id_input = st.text_input(
                        "Employee ID *",
                        value=draft.employee_id,
                        placeholder="e.g., EMP1024",
                    )
                with col2:
                    cat_default = draft.category if draft.category in CATEGORIES else "VPN"
                    cat_index = CATEGORIES.index(cat_default)
                    category_input = st.selectbox("Category *", options=CATEGORIES, index=cat_index)
                with col3:
                    prio_default = draft.priority if draft.priority in PRIORITIES else "Medium"
                    prio_index = PRIORITIES.index(prio_default)
                    priority_input = st.selectbox("Priority *", options=PRIORITIES, index=prio_index)

                title_input = st.text_input(
                    "Issue Title *",
                    value=draft.title,
                    placeholder=f"Brief summary (min {config.tickets.min_title_length} characters)",
                )
                desc_input = st.text_area(
                    "Issue Description *",
                    value=draft.description,
                    placeholder=(
                        "Describe what happened, error messages, and troubleshooting tried "
                        f"(min {config.tickets.min_description_length} characters)..."
                    ),
                    height=100,
                )

                btn_col1, btn_col2 = st.columns([1, 1])
                with btn_col1:
                    submitted = st.form_submit_button(
                        "Submit Ticket", type="primary", use_container_width=True
                    )
                with btn_col2:
                    cancelled = st.form_submit_button("Cancel", use_container_width=True)

            if cancelled:
                memory.show_ticket_form = False
                memory.ticket_draft = TicketDraft()
                memory.ui_messages.append(
                    ChatMessage(
                        role="assistant",
                        content="Ticket creation cancelled. How else can I help you?",
                    )
                )
                st.rerun()

            if submitted:
                if not validate_ticket_form(
                    emp_id_input,
                    title_input,
                    desc_input,
                    min_title_length=config.tickets.min_title_length,
                    min_description_length=config.tickets.min_description_length,
                ):
                    st.warning(
                        "Please fill in a valid Employee ID, a Title "
                        f"({config.tickets.min_title_length}+ chars), and a Description "
                        f"({config.tickets.min_description_length}+ chars)."
                    )
                else:
                    formatted_submission = format_ticket_submission(
                        emp_id_input,
                        category_input,
                        priority_input,
                        title_input,
                        desc_input,
                    )
                    _run_graph_turn(formatted_submission)
                    st.rerun()

    # --- Standard Chat Input ---
    user_input = st.chat_input("Post your query, check status, get help")

    if user_input:
        _run_graph_turn(user_input)
        st.rerun()


if __name__ == "__main__":
    main()
