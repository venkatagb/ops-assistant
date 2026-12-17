from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from config import AppConfig, ConfigError, load_config
from graph import build_agent
from logger import configure_logging_from_cli, get_logger
from schema import ChatMessage, SessionMemory, TicketDraft

logger = get_logger("ui")

# UI choices and fallback text shared by the Streamlit views.
CATEGORIES = ["VPN", "Hardware", "Identity", "Software", "Other"]
PRIORITIES = ["Low", "Medium", "High"]
TICKET_TRIGGER_WORDS = ("ticket", "raise", "create", "incident", "log an issue", "report an issue")
FALLBACK_RESPONSE = "I couldn't generate a response."


# Create a fresh per-browser session state container.
def new_session_memory() -> SessionMemory:
    """Create a fresh Streamlit session memory object."""
    return SessionMemory()


# Decide whether the UI should open the interactive ticket creation form.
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


# Calculate estimated USD cost from token counts and per-million prices.
def estimate_cost(input_tokens: int, output_tokens: int, config: AppConfig) -> float:
    """Estimate query cost from per-million token prices in config.yaml."""
    input_cost = input_tokens / 1_000_000 * config.model.input_cost_per_million
    output_cost = output_tokens / 1_000_000 * config.model.output_cost_per_million
    return input_cost + output_cost


# Format the sidebar execution log for one query/turn.
def build_log_entry(graph_result: dict, config: AppConfig | None = None) -> str:
    """Format a workflow execution log entry from graph state fields."""
    app_config = config or load_config()
    intent = graph_result.get("intent", "unknown")
    emp_id = graph_result.get("employee_id") or "N/A"
    dup = graph_result.get("duplicate_found", False)
    tool_out = graph_result.get("tool_output") or "(No external tool executed)"
    input_tokens = int(graph_result.get("input_tokens", 0) or 0)
    output_tokens = int(graph_result.get("output_tokens", 0) or 0)
    cost = estimate_cost(input_tokens, output_tokens, app_config)
    return (
        f"INTENT: {intent} | EMP: {emp_id} | DUPLICATE: {dup}\n"
        f"TOKENS: {input_tokens} in / {output_tokens} out | EST. COST: ${cost:.6f}\n"
        f"---\n{tool_out}"
    )


# Pre-fill the ticket form from router-extracted values with safe defaults.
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


# Check required ticket form fields before sending them to the graph.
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


# Turn submitted form fields into a normal user message for the graph.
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


# Pick the latest non-empty assistant reply from graph messages.
def extract_final_ai_message(messages: list) -> str:
    """Return the latest non-empty AI message content, or a fallback."""
    return next(
        (m.content for m in reversed(messages) if isinstance(m, AIMessage) and m.content),
        FALLBACK_RESPONSE,
    )


# Create Streamlit memory and compiled graph once per browser session.
def init_session_state(config: AppConfig | None = None) -> None:
    """Initialize Streamlit memory and the compiled agent once per session."""
    if "memory" not in st.session_state:
        st.session_state.memory = new_session_memory()
        logger.debug("Created new session memory thread_id=%s", st.session_state.memory.thread_id)
    if "agent" not in st.session_state:
        st.session_state.agent = build_agent(config or load_config())
        logger.debug("Created compiled agent for Streamlit session")


# Run one user query through the graph, log results, and update UI memory.
def _run_graph_turn(prompt_text: str, config: AppConfig | None = None) -> None:
    """Send a user message (from chat input or ticket form) through the LangGraph agent."""
    app_config = config or load_config()
    memory: SessionMemory = st.session_state.memory
    memory.ui_messages.append(ChatMessage(role="user", content=prompt_text))
    run_config = {"configurable": {"thread_id": memory.thread_id}}
    input_tokens = 0
    output_tokens = 0
    estimated_cost = 0.0
    logger.debug("Starting graph turn thread_id=%s prompt=%r", memory.thread_id, prompt_text)

    try:
        result = st.session_state.agent.invoke(
            {"messages": [HumanMessage(content=prompt_text)]},
            config=run_config,
        )

        input_tokens = int(result.get("input_tokens", 0) or 0)
        output_tokens = int(result.get("output_tokens", 0) or 0)
        estimated_cost = estimate_cost(input_tokens, output_tokens, app_config)
        logger.info(
            "Graph turn complete intent=%s tokens=%d/%d estimated_cost=$%.6f",
            result.get("intent", "unknown"),
            input_tokens,
            output_tokens,
            estimated_cost,
        )
        logger.debug("Graph result state keys=%s", sorted(result.keys()))
        memory.tool_logs.append(build_log_entry(result, app_config))

        if is_ticket_flow(prompt_text, result):
            memory.show_ticket_form = True
            memory.ticket_draft = build_ticket_draft(result)
        else:
            memory.show_ticket_form = False
            memory.ticket_draft = TicketDraft()

        final_ai = extract_final_ai_message(result.get("messages", []))

    except Exception as exc:
        logger.error("Graph turn failed: %s: %s", type(exc).__name__, exc)
        logger.debug("Graph turn failure details", exc_info=True)
        final_ai = f"Workflow error: {type(exc).__name__}: {exc}"
        memory.tool_logs.append(build_log_entry({"tool_output": final_ai}, app_config))
        memory.show_ticket_form = False

    memory.ui_messages.append(
        ChatMessage(
            role="assistant",
            content=final_ai,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
        )
    )


# Streamlit entry point: load config, initialize state, and render the app.
def main() -> None:
    load_dotenv()
    configure_logging_from_cli()
    st.set_page_config(page_title="AI IT Support Assistant", page_icon="🛠️", layout="centered")
    st.title("AI IT Support Assistant")
    st.caption("LangGraph Explicit Workflow • Conditional Router • Ticket Validation • Knowledge Base")

    try:
        config: AppConfig = load_config()
    except ConfigError as exc:
        logger.error("Startup configuration error: %s", exc)
        st.error(f"Configuration error: {exc}")
        st.stop()
        return

    try:
        init_session_state(config)
    except Exception as exc:
        logger.error("Workflow initialization failed: %s: %s", type(exc).__name__, exc)
        logger.debug("Workflow initialization failure details", exc_info=True)
        st.error(
            f"Unable to initialize the AI workflow: {type(exc).__name__}: {exc}. "
            "Check your API key and configuration."
        )
        st.stop()
        return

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
            if msg.role == "assistant":
                st.caption(
                    f"Tokens: {msg.input_tokens:,} in / {msg.output_tokens:,} out • "
                    f"Est. cost: ${msg.estimated_cost_usd:.6f}"
                )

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
                    _run_graph_turn(formatted_submission, config)
                    st.rerun()

    # --- Standard Chat Input ---
    user_input = st.chat_input("Post your query, check status, get help")

    if user_input:
        _run_graph_turn(user_input, config)
        st.rerun()


if __name__ == "__main__":
    main()
