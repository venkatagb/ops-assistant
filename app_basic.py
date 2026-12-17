from __future__ import annotations

import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from graph import build_agent

load_dotenv()

st.set_page_config(page_title="AI IT Support Assistant", page_icon="🛠️", layout="centered")
st.title("AI IT Support Assistant")
st.caption("LangGraph Agentic Workflow • Knowledge Search • Ticket Lookup • Ticket Creation")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "ui_messages" not in st.session_state:
    st.session_state.ui_messages = []
if "tool_logs" not in st.session_state:
    st.session_state.tool_logs = []
if "agent" not in st.session_state:
    st.session_state.agent = build_agent()

with st.sidebar:
    st.subheader("Controls")
    if st.button("Clear / Reset Conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.ui_messages = []
        st.session_state.tool_logs = []
        st.rerun()

    st.subheader("Recent Tool Actions")
    if st.session_state.tool_logs:
        for log in reversed(st.session_state.tool_logs[-6:]):
            st.code(log, language="text")
    else:
        st.write("No tool calls yet.")

for msg in st.session_state.ui_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask about VPN setup, check ticket status, or raise a ticket...")

if user_input:
    st.session_state.ui_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    try:
        result = st.session_state.agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        messages = result["messages"]

        new_tool_logs = []
        for m in messages:
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    new_tool_logs.append(f"CALL {tc['name']}({tc['args']})")
            elif isinstance(m, ToolMessage):
                new_tool_logs.append(f"RESULT {m.name}: {m.content}")
        st.session_state.tool_logs = new_tool_logs

        final_ai = next((m.content for m in reversed(messages) if isinstance(m, AIMessage) and m.content), "")
        if not final_ai:
            final_ai = "I couldn't generate a response."

    except Exception as exc:
        final_ai = f"Workflow error: {exc}"

    st.session_state.ui_messages.append({"role": "assistant", "content": final_ai})
    with st.chat_message("assistant"):
        st.markdown(final_ai)

