# How Tool Calls Work in This Codebase

This document explains the tool-calling flow in `tools.py`, `graph.py`, and `app.py`.

The system uses **explicit/controlled tool calls** rather than native LLM tool calling. The LLM does not emit `tool_calls`; instead, LangGraph nodes invoke the Python tools directly with `.invoke({...})`.

---

## 1. Tool Definitions — `tools.py`

Tools are ordinary Python functions decorated with `@tool` from `langchain_core.tools`:

```python
@tool
def search_knowledge_base(query: str) -> str:
    """Search the local IT knowledge base..."""
    ...

@tool
def lookup_tickets(employee_id: str | None = None, ticket_id: str | None = None) -> str:
    ...

@tool
def create_ticket(
    employee_id: str,
    category: Literal["VPN", "Hardware", "Identity", "Software", "Other"],
    title: str,
    description: str,
    priority: Literal["Low", "Medium", "High"] = "Medium",
) -> str:
    ...
```

The `@tool` decorator wraps each function into a LangChain tool object. The docstring becomes the tool description, and the type annotations define the argument schema, including `Literal` choices for category and priority.

### What each tool does

- `search_knowledge_base(query)`
  - Reads `data/knowledge_base.json`.
  - Tokenizes the query into terms longer than 2 characters.
  - Scores articles by occurrences of those terms in title, category, and steps.
  - Returns the top 3 matching articles formatted as `[KB:<id>] ...`, or a no-match message.

- `lookup_tickets(employee_id=None, ticket_id=None)`
  - Reads `data/employees.csv` via the shared `_load_employees()` / `_find_employee()` helpers.
  - Reads `data/tickets.json`.
  - If `ticket_id` is supplied, searches tickets globally by ticket ID and resolves the employee from the ticket record. No `employee_id` is required.
  - Ticket IDs are normalized so `INC2001`, `inc-2001`, and `INC-2001` all match.
  - If only `employee_id` is supplied, returns that employee's profile and all matching tickets.
  - Returns `[EMPLOYEE] ...` and `[TICKET:<id>] ...` lines, or not-found/no-match messages.

- `create_ticket(employee_id, category, title, description, priority="Medium")`
  - Validates the employee ID exists using the same `_find_employee()` helper.
  - Validates title length (>= 4) and description length (>= 8).
  - Rejects duplicates: an existing `Open` or `In Progress` ticket in the same category for the same employee.
  - Generates the next `INC-<number>` ID starting from `2001`.
  - Appends the ticket with status `Open` and writes `data/tickets.json` atomically via a temporary file and `os.replace`.

---

## 2. Graph State — `graph.py`

The graph uses an explicit `AgentState` TypedDict:

```python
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
```

- `messages` uses `add_messages` so conversation history accumulates.
- The remaining fields hold the router's extracted parameters and the tool result for the current turn.
- `MemorySaver` checkpoints state per `thread_id`, so fields like `employee_id` can persist across turns when the router omits them.

---

## 3. Step-by-Step Tool-Calling Flow

### Step 1: Router LLM extracts structured fields

`build_agent()` creates:

```python
base_llm = ChatOpenAI(model=model_name, temperature=0)
router_llm = base_llm.with_structured_output(RouteDecision)
```

`RouteDecision` is a Pydantic model with fields:

- `intent`: one of `knowledge`, `lookup`, `create`, `clarify`
- `employee_id`
- `ticket_id`
- `category`
- `title`
- `description`
- `priority`
- `missing_info_prompt`

The `conditional_router` node calls:

```python
decision: RouteDecision = router_llm.invoke(
    [SystemMessage(content=ROUTER_PROMPT), *state["messages"]]
)
```

This call does **not** execute a tool. It only classifies the request and extracts typed parameters.

Example decisions:

- "How do I fix VPN?" → `intent="knowledge"`
- "Check my tickets, EMP1024" → `intent="lookup"`, `employee_id="EMP1024"`
- "Look up INC-2001" → `intent="lookup"`, `ticket_id="INC-2001"` (no employee ID required)
- "Create a VPN ticket for EMP1024..." → `intent="create"` plus fields
- Missing required ticket fields → `intent="clarify"` plus `missing_info_prompt`

The router preserves previously extracted context values when the current decision omits them:

```python
"employee_id": decision.employee_id or state.get("employee_id"),
```

`ticket_id` is intentionally **not** persisted across turns, because a stale ticket ID would override a later employee-scoped lookup or create flow:

```python
"ticket_id": decision.ticket_id,
```

It also resets per-turn fields:

```python
"duplicate_found": False,
"tool_output": "",
```

### Step 2: Graph routing selects the tool path

`route_after_router` maps intent to a node:

```python
if intent == "knowledge":
    return "knowledge_node"
if intent in {"lookup", "create"}:
    return "search_ticket_node"
return "respond_node"  # clarify
```

The **graph structure**, not LLM tool-call messages, decides which Python tool runs.

### Step 3: Nodes invoke tools directly with `.invoke({...})`

Because tools are decorated with `@tool`, they are invoked with a dictionary of arguments.

#### `knowledge_node`

```python
last_user_msg = next(
    (m.content for m in reversed(state["messages"]) if m.type == "human"), ""
)
kb_result = search_knowledge_base.invoke({"query": last_user_msg})
return {"tool_output": kb_result}
```

Takes the latest human message and calls the knowledge base search tool.

#### `search_ticket_node`

Runs for both `lookup` and `create` intents:

```python
emp_id = state.get("employee_id") or ""
# Ticket-ID lookup is global; create/lookup-by-employee stays scoped
# to the employee and ignores any stale ticket_id from earlier turns.
ticket_id = state.get("ticket_id") if state.get("intent") == "lookup" else None
lookup_result = lookup_tickets.invoke(
    {"employee_id": emp_id or None, "ticket_id": ticket_id}
)
```

For a `lookup` intent, the graph passes `ticket_id` when present and lets the tool resolve the employee from the ticket. For a `create` intent, it deliberately ignores `ticket_id` and looks up the employee's existing tickets for duplicate detection.

When the intent is `create`, it also performs a duplicate check by parsing the lookup output:

```python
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
```

If a duplicate is found, `duplicate_found` is set to `True` and the graph skips ticket creation.

#### `create_ticket_node`

```python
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
```

Calls the ticket creation tool and combines its output with the earlier lookup output.

### Step 4: Conditional edge after ticket search

`route_after_ticket_search`:

```python
if state.get("intent") == "create" and not state.get("duplicate_found"):
    return "create_ticket_node"
return "respond_node"
```

So:

- `create` + no duplicate → run `create_ticket_node`
- `create` + duplicate → go to `respond_node`
- `lookup` → go to `respond_node`

### Step 5: Responder LLM summarizes tool output

`respond_node`:

```python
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
```

The responder LLM receives the tool output in a system message and generates a natural-language reply grounded in it. It does not decide whether to call tools.

For `clarify`, the router's `missing_info_prompt` is returned directly without an LLM call.

---

## 4. Full Graph Shape

```text
START
  ↓
conditional_router (LLM structured output)
  ├── knowledge → knowledge_node → search_knowledge_base
  │                                 ↓
  │                             respond_node → END
  │
  ├── lookup/create → search_ticket_node → lookup_tickets
  │                        ├── create + not duplicate → create_ticket_node → create_ticket
  │                        │                                              ↓
  │                        │                                          respond_node → END
  │                        └── duplicate / lookup → respond_node → END
  │
  └── clarify → respond_node → END
```

Graph assembly in `build_agent()`:

```python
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
```

---

## 5. App Integration — `app.py`

### Session setup

While the Streamlit session state is initialized, `app.py` creates:

- `thread_id`: a UUID used as the LangGraph checkpoint thread.
- `ui_messages`: chat history for rendering.
- `tool_logs`: execution trace entries.
- `agent`: the compiled graph from `build_agent()`.
- `show_ticket_form` / `ticket_draft`: UI state for the interactive ticket form.

### Running a turn

`_run_graph_turn(prompt_text)`:

```python
config = {"configurable": {"thread_id": st.session_state.thread_id}}

result = st.session_state.agent.invoke(
    {"messages": [HumanMessage(content=prompt_text)]},
    config=config,
)
```

The graph runs, using the checkpointer and `thread_id` to retain prior state/messages.

### Logging tool activity

After the graph returns, `app.py` reads explicit state fields and appends a formatted log entry:

```python
intent = result.get("intent", "unknown")
emp_id = result.get("employee_id") or "N/A"
dup = result.get("duplicate_found", False)
tool_out = result.get("tool_output") or "(No external tool executed)"

log_entry = (
    f"INTENT: {intent} | EMP: {emp_id} | DUPLICATE: {dup}\n"
    f"---\n{tool_out}"
)
st.session_state.tool_logs.append(log_entry)
```

These logs are displayed in the sidebar under "Workflow & Tool Execution Logs".

### Clarification and ticket form

`_is_ticket_flow(user_text, graph_result)` checks whether the turn is part of a ticket creation flow:

- `intent == "create"` returns `False` (the creation flow already completed or was blocked as duplicate).
- `intent == "clarify"` returns `True` if the user text contains ticket-related trigger words or the router extracted draft fields (`category`, `title`, `description`).

When true, `app.py` shows an interactive form pre-filled from `ticket_draft`. On submit, the form values are formatted into a message:

```text
Create a support ticket with these details:
- Employee ID: ...
- Category: ...
- Priority: ...
- Title: ...
- Description: ...
```

That message is passed back through `_run_graph_turn(...)`, so the router extracts the fields and the normal `lookup`/duplicate-check/`create_ticket` tool flow executes.

### Final response

`app.py` finds the last non-empty `AIMessage` in `result["messages"]` and displays it as the assistant reply. Exceptions from graph execution are caught and shown as `Workflow error: ...`.

---

## Summary

| Aspect | Implementation |
|---|---|
| Tool definitions | `@tool`-decorated functions in `tools.py` |
| Tool execution | Direct `.invoke({...})` inside LangGraph nodes |
| Decision maker | Router LLM with `with_structured_output(RouteDecision)` |
| Routing | Explicit conditional edges in `graph.py` |
| Duplicate handling | Checked in `search_ticket_node` before `create_ticket_node` |
| Final response | Responder LLM grounded in `state["tool_output"]` |
| Conversation memory | `MemorySaver` checkpointer keyed by `thread_id` |
| App integration | `app.py` invokes compiled graph, logs `tool_output`, renders form/reply |
