from __future__ import annotations

import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from graph import build_agent

load_dotenv()

st.set_page_config(page_title="AI IT Support Assistant", page_icon="🛠️", layout="centered")
st.title("AI IT Support Assistant")
st.caption("LangGraph Explicit Workflow • Conditional Router • Ticket Validation • Knowledge Base")

CATEGORIES = ["VPN", "Hardware", "Identity", "Software", "Other"]
PRIORITIES = ["Low", "Medium", "High"]

# --- Session State Initialization ---
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []
if "tool_logs" not in st.session_state:
    st.session_state.tool_logs = []
if "agent" not in st.session_state:
    st.session_state.agent = build_agent()
if "show_ticket_form" not in st.session_state:
    st.session_state.show_ticket_form = False
if "ticket_draft" not in st.session_state:
    st.session_state.ticket_draft = {}


def _is_ticket_flow(user_text: str, graph_result: dict) -> bool:
    """Detect whether the current turn is part of a ticket creation flow."""
    intent = graph_result.get("intent")
    if intent == "create":
        # If create already completed (or was blocked as duplicate), close the form
        return False
    if intent == "clarify":
        # Check if user asked to create/raise a ticket OR router already extracted ticket fields
        trigger_words = ("ticket", "raise", "create", "incident", "log an issue", "report an issue")
        has_ticket_keyword = any(w in user_text.lower() for w in trigger_words)
        has_draft_fields = any(
            graph_result.get(k) for k in ("category", "title", "description")
        )
        return has_ticket_keyword or has_draft_fields
    return False


def _run_graph_turn(prompt_text: str) -> None:
    """Send a user message (from chat input or ticket form) through the LangGraph agent."""
    st.session_state.ui_messages.append({"role": "user", "content": prompt_text})
    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    try:
        result = st.session_state.agent.invoke(
            {"messages": [HumanMessage(content=prompt_text)]},
            config=config,
        )

        intent = result.get("intent", "unknown")
        emp_id = result.get("employee_id") or "N/A"
        dup = result.get("duplicate_found", False)
        tool_out = result.get("tool_output") or "(No external tool executed)"

        log_entry = (
            f"INTENT: {intent} | EMP: {emp_id} | DUPLICATE: {dup}\n"
            f"---\n{tool_out}"
        )
        st.session_state.tool_logs.append(log_entry)

        # Toggle interactive ticket creation form if required fields are missing
        if _is_ticket_flow(prompt_text, result):
            st.session_state.show_ticket_form = True
            st.session_state.ticket_draft = {
                "employee_id": result.get("employee_id") or "",
                "category": result.get("category") if result.get("category") in CATEGORIES else "VPN",
                "title": result.get("title") or "",
                "description": result.get("description") or "",
                "priority": result.get("priority") if result.get("priority") in PRIORITIES else "Medium",
            }
        else:
            st.session_state.show_ticket_form = False
            st.session_state.ticket_draft = {}

        messages = result.get("messages", [])
        final_ai = next(
            (m.content for m in reversed(messages) if isinstance(m, AIMessage) and m.content),
            "I couldn't generate a response.",
        )

    except Exception as exc:
        final_ai = f"Workflow error: {exc}"
        st.session_state.tool_logs.append(f"ERROR: {exc}")
        st.session_state.show_ticket_form = False

    st.session_state.ui_messages.append({"role": "assistant", "content": final_ai})


# --- Sidebar Controls & Execution Trace ---
with st.sidebar:
    st.subheader("Controls")
    if st.button("Clear / Reset Conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.ui_messages = []
        st.session_state.tool_logs = []
        st.session_state.show_ticket_form = False
        st.session_state.ticket_draft = {}
        st.rerun()

    st.subheader("Workflow & Tool Execution Logs")
    if st.session_state.tool_logs:
        for log in reversed(st.session_state.tool_logs[-6:]):
            st.code(log, language="text")
    else:
        st.write("No workflow runs yet.")

# --- Render Chat History ---
for msg in st.session_state.ui_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Interactive Ticket Form (Shown when Create Flow Needs Details) ---
if st.session_state.show_ticket_form:
    draft = st.session_state.ticket_draft
    with st.container(border=True):
        st.subheader("Raise IT Support Ticket")
        st.caption("Complete the required details below so the assistant can validate duplicates and submit your ticket.")

        with st.form("ticket_creation_form", clear_on_submit=False):
            col1, col2, col3 = st.columns(3)
            with col1:
                emp_id_input = st.text_input(
                    "Employee ID *",
                    value=draft.get("employee_id", ""),
                    placeholder="e.g., EMP1024",
                )
            with col2:
                cat_default = draft.get("category", "VPN")
                cat_index = CATEGORIES.index(cat_default) if cat_default in CATEGORIES else 0
                category_input = st.selectbox("Category *", options=CATEGORIES, index=cat_index)
            with col3:
                prio_default = draft.get("priority", "Medium")
                prio_index = PRIORITIES.index(prio_default) if prio_default in PRIORITIES else 1
                priority_input = st.selectbox("Priority *", options=PRIORITIES, index=prio_index)

            title_input = st.text_input(
                "Issue Title *",
                value=draft.get("title", ""),
                placeholder="Brief summary (min 4 characters)",
            )
            desc_input = st.text_area(
                "Issue Description *",
                value=draft.get("description", ""),
                placeholder="Describe what happened, error messages, and troubleshooting tried (min 8 characters)...",
                height=100,
            )

            btn_col1, btn_col2 = st.columns([1, 1])
            with btn_col1:
                submitted = st.form_submit_button("Submit Ticket", type="primary", use_container_width=True)
            with btn_col2:
                cancelled = st.form_submit_button("Cancel", use_container_width=True)

        if cancelled:
            st.session_state.show_ticket_form = False
            st.session_state.ticket_draft = {}
            st.session_state.ui_messages.append(
                {"role": "assistant", "content": "Ticket creation cancelled. How else can I help you?"}
            )
            st.rerun()

        if submitted:
            if not emp_id_input.strip() or len(title_input.strip()) < 4 or len(desc_input.strip()) < 8:
                st.warning("Please fill in a valid Employee ID, a Title (4+ chars), and a Description (8+ chars).")
            else:
                formatted_submission = (
                    f"Create a support ticket with these details:\n"
                    f"- Employee ID: {emp_id_input.strip().upper()}\n"
                    f"- Category: {category_input}\n"
                    f"- Priority: {priority_input}\n"
                    f"- Title: {title_input.strip()}\n"
                    f"- Description: {desc_input.strip()}"
                )
                _run_graph_turn(formatted_submission)
                st.rerun()

# --- Standard Chat Input ---
user_input = st.chat_input("Ask about VPN setup, check ticket status, or raise a ticket...")

if user_input:
    _run_graph_turn(user_input)
    st.rerun()
