# AI IT Support Assistant — Beginner's Guide

This project is a small **Streamlit chat app** that helps employees:

- search an IT knowledge base,
- look up existing support tickets,
- create new support tickets.

It is built with **LangGraph**, which lets us control the conversation as a clear step-by-step workflow instead of letting the LLM call tools freely.

---

## 1. Project files at a glance

| File | Purpose |
|---|---|
| `config.yaml` | Human-edited settings: model name, temperature, prices, top-k results, file paths, ticket rules. |
| `config.py` | Loads and validates `config.yaml` into typed Python objects. |
| `schema.py` | Data shapes used by the agent and Streamlit UI. |
| `tools.py` | The three tools that read/write local data files. |
| `nodes.py` | The workflow steps (nodes) and routing decisions. |
| `graph.py` | Connects nodes into a LangGraph workflow and compiles it. |
| `logger.py` | Simple logging setup with aspect labels, optional timestamps, and `--debug`. |
| `app.py` | Streamlit user interface and session state handling. |
| `data/` | Local JSON/CSV files used by the tools. |
| `tests.ipynb` | Notebook with tests for config, schemas, tools, nodes, graph, and UI helpers. |

The `*_basic.py` files are older examples kept separately and are not the main flow.

---

## 2. The big picture

When a user types a query in Streamlit:

```text
User query
   ↓
Streamlit app.py
   ↓
LangGraph graph.py
   ↓
conditional_router  (LLM decides intent + extracts fields)
   ├── knowledge → knowledge_node → search_knowledge_base
   │                                  ↓
   │                             respond_node → final answer
   │
   ├── lookup/create → search_ticket_node → lookup_tickets
   │                        ├── create + no duplicate → create_ticket_node
   │                        │                              ↓
   │                        │                         create_ticket
   │                        │                              ↓
   │                        │                         respond_node
   │                        └── duplicate / lookup → respond_node
   │
   └── clarify → respond_node → follow-up question
```

The final assistant reply is stored back in Streamlit memory along with token usage and estimated cost.

---

## 3. Configuration flow (`config.yaml` + `config.py`)

### `config.yaml`

Settings are grouped into sections:

- `model`: LLM name, temperature, max tokens, and per-million-token input/output prices.
- `router`: temperature for the routing LLM.
- `knowledge_base`: how many results to return (`top_k`) and shortest usable search term.
- `tickets`: starting ticket number, minimum title/description lengths, default priority, duplicate statuses.
- `storage`: paths to the knowledge base, tickets, and employees files.
- `app`: Streamlit log display limit.

Defaults are intentionally low/conservative, for example:

```yaml
model:
  temperature: 0.0
  max_tokens: 512
knowledge_base:
  top_k: 3
```

### `config.py`

| Function / class | What it does |
|---|---|
| `ConfigError` | Friendly error type for missing, malformed, or invalid config. |
| `ModelConfig`, `RouterConfig`, `KnowledgeBaseConfig`, `TicketConfig`, `StorageConfig`, `AppUiConfig` | Pydantic models for each YAML section. They validate values and provide defaults. |
| `AppConfig` | Root object containing all config sections. |
| `_deep_merge(base, override)` | Recursively merges user YAML values over defaults so omitted fields keep their default values. |
| `load_config(path=None)` | Reads `config.yaml`, validates it, and returns an `AppConfig`. Raises `ConfigError` on bad YAML/values. |
| `resolve_path(path)` | Turns a relative path from config into a full path under the project folder. |

---

## 4. Schemas (`schema.py`)

### `RouteDecision` (Pydantic model)

This is the structured output requested from the router LLM. The LLM must return fields like:

- `intent`: `"knowledge"`, `"lookup"`, `"create"`, or `"clarify"`
- `employee_id`
- `ticket_id`
- `category`
- `title`
- `description`
- `priority`
- `missing_info_prompt`

Using a typed schema makes the router's output predictable and easy to validate.

### `AgentState` (TypedDict)

This is the shared state passed between LangGraph nodes.

- `messages`: full chat history, appended with `add_messages`.
- `intent`, `employee_id`, `ticket_id`, `category`, `title`, `description`, `priority`: extracted route fields.
- `duplicate_found`: whether ticket creation was blocked by an active duplicate.
- `tool_output`: text returned by the selected tool.
- `missing_info_prompt`: follow-up question for clarification.
- `input_tokens`, `output_tokens`: token counters for the current query.

### `ChatMessage` (Pydantic model)

One message shown in the Streamlit chat. Assistant messages also store:

- `input_tokens`
- `output_tokens`
- `estimated_cost_usd`

### `TicketDraft` (Pydantic model)

Holds pre-filled values for the interactive ticket form.

### `SessionMemory` (Pydantic model)

Stores one browser session's UI state:

- `thread_id`: used by LangGraph's checkpointer.
- `ui_messages`: chat messages to render.
- `tool_logs`: sidebar execution logs.
- `show_ticket_form`: whether the ticket form is visible.
- `ticket_draft`: current form draft.

---

## 5. Tools (`tools.py`)

Tools are plain functions decorated with `@tool`. They are called directly by graph nodes.

### Shared helpers

| Helper | What it does |
|---|---|
| `DataFileError` | Error raised when a data file is missing, unreadable, or malformed. |
| `configure_tools(config)` | Sets the active config used by tools, mainly for tests. |
| `get_config()` | Lazily loads the active config on first use. |
| `_storage_path(attribute)` | Resolves a configured file path. |
| `_load_json(path, required=True)` | Loads and validates a JSON list; raises `DataFileError` on problems. |
| `_load_employees()` | Loads employee rows from `employees.csv`. |
| `_find_employee(employee_id)` | Finds one employee by ID. |
| `_normalize_ticket_id(ticket_id)` | Normalizes IDs so `INC2001`, `inc-2001`, and `INC-2001` all match. |
| `_save_json_atomic(path, data)` | Writes JSON via a temp file and safely replaces the original. |

### Tool functions

#### `search_knowledge_base(query)`

- Loads `knowledge_base.json`.
- Splits the query into terms of at least `min_term_length` characters.
- Scores articles by term occurrences in title, category, and steps.
- Returns the top `top_k` matches as `[KB:<id>] ...`.
- Returns `[ERROR] ...` if the data file is unavailable.

#### `lookup_tickets(employee_id=None, ticket_id=None)`

- Can look up by **ticket ID alone** or by **employee ID**.
- Ticket ID lookup searches all tickets and resolves the employee from the ticket record.
- Employee lookup returns that employee's profile and all their tickets.
- Returns `[EMPLOYEE] ...` and `[TICKET:<id>] ...` lines.
- Returns `[ERROR] ...` for data or runtime failures.

#### `create_ticket(employee_id, category, title, description, priority="Medium")`

- Validates the employee exists.
- Validates title/description lengths from config.
- Checks for an existing active ticket in the same category for the same employee.
- Generates the next `INC-<number>` ticket ID.
- Saves the new ticket atomically to `tickets.json`.
- Returns `[CREATED] ...`, `[DUPLICATE] ...`, or `[ERROR] ...`.

`TOOLS` is the list of the three tool objects used by the basic tool-calling example.

---

## 6. Nodes (`nodes.py`)

Nodes are the steps inside the LangGraph workflow. Each node receives `AgentState` and returns a dictionary of state updates.

### `conditional_router(state, router_llm)`

- Sends the conversation to the router LLM with `ROUTER_PROMPT`.
- Receives a `RouteDecision` (using `include_raw=True` so token usage is available).
- Preserves previously shared `employee_id`, `category`, `title`, `description`.
- Does **not** persist `ticket_id` across turns, avoiding stale lookups.
- Resets per-turn fields like `duplicate_found` and `tool_output`.
- Captures router input/output tokens.
- If the router API fails or returns invalid output, returns a safe `clarify` state with an `[ERROR]` message.

### `knowledge_node(state)`

- Takes the latest human message.
- Calls `search_knowledge_base.invoke({"query": ...})`.
- Stores the result in `tool_output`.

### `search_ticket_node(state)`

- Calls `lookup_tickets.invoke(...)` for `lookup` and `create` intents.
- For `create`, scans the ticket lines for an active ticket in the same category.
- If a duplicate exists, sets `duplicate_found=True` and replaces output with `[DUPLICATE] ...`.

### `create_ticket_node(state)`

- Calls `create_ticket.invoke(...)`.
- Appends the creation result to the existing `tool_output`.

### `respond_node(state, base_llm)`

- For `clarify`, returns `missing_info_prompt` directly.
- Otherwise sends the responder prompt plus `tool_output` to the LLM.
- Returns the final `AIMessage`.
- Adds responder token counts to the router's token counts.
- Catches API failures and returns a friendly `[ERROR]` message.

### Helper functions

| Function | What it does |
|---|---|
| `extract_token_usage(message)` | Reads `usage_metadata` or `response_metadata` to get input/output token counts. |
| `_router_failure_result(state, error_message, raw_message)` | Builds a safe error response when routing fails. |
| `route_after_router(state)` | Chooses `knowledge_node`, `search_ticket_node`, or `respond_node` based on intent. |
| `route_after_ticket_search(state)` | Chooses `create_ticket_node` only for `create` with no duplicate; otherwise `respond_node`. |

---

## 7. Graph (`graph.py`)

### `_build_llms(config, model_name=None)`

Creates:

- `base_llm`: responder LLM with configured model/temperature.
- `router_llm`: LLM wrapped with `.with_structured_output(RouteDecision, include_raw=True)`.

### `build_agent(config=None, model_name=None)`

- Creates a `StateGraph(AgentState)`.
- Registers all five nodes.
- Connects edges:
  - `START → conditional_router`
  - conditional edges from router to knowledge/ticket/respond nodes
  - `knowledge_node → respond_node`
  - conditional edges from ticket search to create or respond
  - `create_ticket_node → respond_node`
  - `respond_node → END`
- Compiles with `MemorySaver()` so each `thread_id` keeps conversation history between Streamlit turns.

---

## 8. Streamlit app flow (`app.py`)

### Helper functions

| Function | What it does |
|---|---|
| `new_session_memory()` | Creates fresh `SessionMemory`. |
| `is_ticket_flow(user_text, graph_result)` | Decides whether to show the ticket form. |
| `estimate_cost(input_tokens, output_tokens, config)` | Calculates USD cost using per-million token prices. |
| `build_log_entry(graph_result, config)` | Formats sidebar log including intent, employee, duplicate flag, tokens, cost, and tool output. |
| `build_ticket_draft(graph_result)` | Creates a safe `TicketDraft` pre-filled from router fields. |
| `validate_ticket_form(...)` | Checks required form fields and minimum lengths. |
| `format_ticket_submission(...)` | Converts form fields into a chat message for the graph. |
| `extract_final_ai_message(messages)` | Picks the last non-empty assistant message. |
| `init_session_state(config)` | Initializes `st.session_state.memory` and `st.session_state.agent`. |
| `_run_graph_turn(prompt_text, config)` | Invokes the graph, saves logs/results, tracks tokens/cost, and updates UI memory. |
| `main()` | Streamlit entry point: loads dotenv/config, handles startup errors, renders sidebar/chat/form. |

### One query's journey through Streamlit

1. `main()` loads configuration with `load_config()`.
   - If config is invalid, it shows `st.error(...)` and stops.
2. `init_session_state(config)` creates a `SessionMemory` and compiles the graph.
   - If agent creation fails (for example missing API key), it shows a friendly error.
3. User types a query or submits the ticket form.
4. `_run_graph_turn(prompt_text, config)` appends the user message and calls:

   ```python
   agent.invoke({"messages": [HumanMessage(content=prompt_text)]},
                config={"configurable": {"thread_id": memory.thread_id}})
   ```

5. The graph runs its nodes and returns the final state.
6. The app reads:
   - `intent`, `employee_id`, `duplicate_found`, `tool_output`
   - `input_tokens`, `output_tokens`
7. `estimate_cost(...)` calculates the query price.
8. A log entry is added to the sidebar.
9. If the turn needs ticket details, the ticket form is shown/pre-filled.
10. The assistant message is stored with token/cost stats and rendered with:

    ```text
    Tokens: <input> in / <output> out • Est. cost: $<cost>
    ```

### Ticket creation flow

- If the router says `clarify` and the user seems to be creating a ticket (or fields were extracted), the form appears.
- Submitting the form formats a normal user message containing all fields and sends it through the same graph.
- The graph validates the employee, checks duplicates with `lookup_tickets`, then calls `create_ticket`.

---

## 9. Error handling summary

| Scenario | Handled where | Result |
|---|---|---|
| Missing/malformed `config.yaml` | `config.py` | Raises `ConfigError`; Streamlit shows error. |
| Missing/invalid data files | `tools.py` | Tools return `[ERROR] ...` instead of crashing. |
| Tool runtime failure | `nodes.py` + `tools.py` | Tool output contains error text. |
| Router LLM API failure | `nodes.py` | Safe `clarify` state with error message. |
| Responder LLM API failure | `nodes.py` | Friendly `[ERROR]` assistant message. |
| Missing API key at startup | `app.py` | Streamlit shows initialization error. |
| Generic graph/UI runtime error | `app.py` | Caught per turn and shown as workflow error. |

---

## 10. Token counting and cost

Token counts come from LangChain message metadata:

- Router tokens: captured because router uses `include_raw=True`.
- Responder tokens: captured from the LLM reply message.
- Total per query = router tokens + responder tokens.

Cost formula:

```text
cost = (input_tokens / 1,000,000) * input_cost_per_million
     + (output_tokens / 1,000,000) * output_cost_per_million
```

Prices are configured in `config.yaml` under `model`.

---

## 11. Logging

`logger.py` wraps Python's built-in `logging` module with a small, app-specific API.

Each log line shows:

```text
[2026-12-17 10:22:34] [TOOL] [INFO] lookup_tickets returned 3 ticket(s) for employee_id=EMP1024
```

- **Datetime** is optional (`include_datetime=True` by default).
- **Aspect** labels the source: `CONFIG`, `TOOL`, `LLM`, `GRAPH`, or `UI`.
- **Level** is standard `DEBUG`, `INFO`, `WARNING`, or `ERROR`.

Use the helper loggers in code:

```python
from logger import get_logger

logger = get_logger("tool")
logger.info("lookup_tickets called")
logger.debug("extra details shown only in debug mode")
```

### Command-line options

By default the app logs at `INFO` level with timestamps.

```bash
streamlit run app.py -- --debug          # enable DEBUG logs
streamlit run app.py -- --no-datetime    # hide timestamps
streamlit run app.py -- --debug --no-datetime
```

With `--debug`, extra diagnostic details such as exception tracebacks and full config values are logged.

---

## 12. Running the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Make sure `.env` contains your OpenAI API key, for example:

```text
OPENAI_API_KEY=sk-...
```

---

## 13. Running the tests

Open `tests.ipynb` in Jupyter and run all cells, or execute the code cells from the project root. The notebook tests config loading, error cases, schemas, tools, nodes, graph construction, logging, and Streamlit helper functions.
