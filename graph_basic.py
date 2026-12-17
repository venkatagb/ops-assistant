from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import TOOLS

SYSTEM_PROMPT = """You are an AI IT Support Operations Assistant.
Follow these strict rules:
1. Use `search_knowledge_base` for how-to or troubleshooting questions.
2. Use `lookup_tickets` when checking employee profiles or existing ticket status.
3. Before calling `create_ticket`, ensure you have employee_id, category, title, and description. If any are missing, ask concise follow-up questions instead of guessing.
4. Never invent ticket IDs, statuses, or employee records.
5. Clearly distinguish retrieved facts ([KB:...], [TICKET:...], [CREATED], [DUPLICATE]) from your general recommendations.
6. Respect duplicate-ticket warnings and report errors transparently.
"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_agent(model_name: str = "gpt-4o-mini"):
    llm = ChatOpenAI(model=model_name, temperature=0).bind_tools(TOOLS)

    def assistant_node(state: AgentState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = llm.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("assistant", assistant_node)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    builder.add_edge("assistant", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)

