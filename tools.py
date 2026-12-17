from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from config import AppConfig, load_config, resolve_path


# Internal error type used to turn missing/bad data files into safe tool messages.
class DataFileError(RuntimeError):
    """Raised when a tool data file is missing, unreadable, or malformed."""


_CONFIG: AppConfig | None = None


# Swap the active config used by tools; handy for isolated tests.
def configure_tools(config: AppConfig | None = None) -> AppConfig:
    """Replace the config used by tools (also useful for isolated tests)."""
    global _CONFIG
    _CONFIG = config or load_config()
    return _CONFIG


# Lazily load the active config so importing tools does not fail early.
def get_config() -> AppConfig:
    """Return the active tool config, loading config.yaml on first use."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


# Resolve one configured storage path (knowledge base, tickets, or employees).
def _storage_path(attribute: str) -> Path:
    return resolve_path(getattr(get_config().storage, attribute))


# Load and validate a JSON list file, raising DataFileError on failure.
def _load_json(path: Path, *, required: bool = True) -> list[dict]:
    if not path.exists():
        if required:
            raise DataFileError(f"Data file not found: {path}")
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise DataFileError(f"Invalid JSON in '{path}': {exc}") from exc
    except OSError as exc:
        raise DataFileError(f"Could not read '{path}': {exc}") from exc
    if not isinstance(data, list):
        raise DataFileError(f"Expected a JSON list in '{path}'.")
    return data


# Load all employee rows from the configured CSV file.
def _load_employees() -> list[dict]:
    """Load employee records from the configured CSV file."""
    employees_path = _storage_path("employees_path")
    if not employees_path.exists():
        raise DataFileError(f"Employee data file not found: {employees_path}")
    try:
        with employees_path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except OSError as exc:
        raise DataFileError(f"Could not read '{employees_path}': {exc}") from exc


# Find one employee by ID using shared CSV loading.
def _find_employee(employee_id: str) -> dict | None:
    """Return the employee record matching employee_id, if it exists."""
    emp_id = employee_id.strip().upper()
    return next(
        (e for e in _load_employees() if e["employee_id"].upper() == emp_id),
        None,
    )


# Canonicalize ticket IDs so INC2001, inc-2001, and INC-2001 match.
def _normalize_ticket_id(ticket_id: str) -> str:
    """Normalize ticket IDs so INC2001 and inc-2001 both match INC-2001."""
    normalized = ticket_id.strip().upper().replace(" ", "").replace("_", "-")
    if normalized.startswith("INC") and "-" not in normalized:
        normalized = f"INC-{normalized[3:]}"
    return normalized


# Write JSON to a temp file first, then atomically replace the original.
def _save_json_atomic(path: Path, data: list[dict]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, path)
    except OSError as exc:
        raise DataFileError(f"Could not save '{path}': {exc}") from exc


# Tool 1: score local knowledge-base articles against the user's query.
@tool
def search_knowledge_base(query: str) -> str:
    """Search the local IT knowledge base for troubleshooting articles and runbooks."""
    try:
        config = get_config()
        articles = _load_json(_storage_path("knowledge_base_path"))
        min_term_length = config.knowledge_base.min_term_length
        terms = [t.lower() for t in query.split() if len(t) >= min_term_length]
        scored: list[tuple[int, dict]] = []

        for article in articles:
            haystack = (
                f"{article.get('title', '')} {article.get('category', '')} "
                f"{article.get('steps', '')}"
            ).lower()
            score = sum(haystack.count(term) for term in terms)
            if score > 0:
                scored.append((score, article))

        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            return "[KB] No matching knowledge base articles found."

        lines = []
        for _, art in scored[: config.knowledge_base.top_k]:
            lines.append(
                f"[KB:{art['id']}] {art['title']} ({art['category']}): {art['steps']}"
            )
        return "\n".join(lines)
    except DataFileError as exc:
        return f"[ERROR] Knowledge base unavailable: {exc}"
    except Exception as exc:
        return f"[ERROR] Knowledge base search failed: {exc}"


# Tool 2: look up tickets globally by ticket ID or by employee ID.
@tool
def lookup_tickets(employee_id: str | None = None, ticket_id: str | None = None) -> str:
    """Look up IT support tickets by ticket ID or by employee ID.

    A ticket_id lookup does not require an employee_id; the employee is resolved
    from the matching ticket record.
    """
    try:
        tickets = _load_json(_storage_path("tickets_path"))
        emp_id = (employee_id or "").strip().upper()

        if ticket_id:
            target_ticket_id = _normalize_ticket_id(ticket_id)
            matches = [
                t
                for t in tickets
                if _normalize_ticket_id(t["ticket_id"]) == target_ticket_id
            ]
            if matches:
                # A ticket ID is globally unique, so use its owner rather than
                # requiring the caller to supply an employee ID.
                emp_id = matches[0]["employee_id"].strip().upper()
            elif not emp_id:
                return f"[TICKET] No matching ticket found for {target_ticket_id}."
        elif emp_id:
            matches = [t for t in tickets if t["employee_id"].upper() == emp_id]
        else:
            return "[ERROR] Provide an employee_id or ticket_id to look up tickets."

        employee = _find_employee(emp_id) if emp_id else None
        emp_summary = (
            f"[EMPLOYEE] {employee['name']} ({employee['employee_id']}, {employee['department']}, {employee['device']})"
            if employee
            else f"[EMPLOYEE] Profile not found for {emp_id}."
        )

        if not matches:
            return f"{emp_summary}\n[TICKET] No matching tickets found."

        ticket_lines = [
            f"[TICKET:{t['ticket_id']}] {t['title']} | Category: {t['category']} | "
            f"Priority: {t['priority']} | Status: {t['status']}"
            for t in matches
        ]
        return "\n".join([emp_summary, *ticket_lines])
    except DataFileError as exc:
        return f"[ERROR] Ticket lookup data unavailable: {exc}"
    except Exception as exc:
        return f"[ERROR] Ticket lookup failed: {exc}"


# Tool 3: validate, duplicate-check, and create a new ticket record.
@tool
def create_ticket(
    employee_id: str,
    category: Literal["VPN", "Hardware", "Identity", "Software", "Other"],
    title: str,
    description: str,
    priority: Literal["Low", "Medium", "High"] = "Medium",
) -> str:
    """Create a new IT support ticket after validating required fields and checking for duplicates."""
    try:
        config = get_config()
        emp_id = employee_id.strip().upper()
        if not _find_employee(emp_id):
            return f"[ERROR] Cannot create ticket: unknown employee_id '{emp_id}'. Ask the user to verify their ID."

        ticket_settings = config.tickets
        if (
            len(title.strip()) < ticket_settings.min_title_length
            or len(description.strip()) < ticket_settings.min_description_length
        ):
            return "[ERROR] Cannot create ticket: provide a clearer title and issue description."

        tickets_path = _storage_path("tickets_path")
        tickets = _load_json(tickets_path)

        # Duplicate check: avoid opening a second active ticket in the same category for the same user.
        duplicate_statuses = set(ticket_settings.duplicate_statuses)
        duplicate = next(
            (
                t
                for t in tickets
                if t["employee_id"].upper() == emp_id
                and t["category"].lower() == category.lower()
                and t["status"] in duplicate_statuses
            ),
            None,
        )
        if duplicate:
            return (
                f"[DUPLICATE] Active {category} ticket already exists: {duplicate['ticket_id']} "
                f"({duplicate['title']}, Status: {duplicate['status']}). No new ticket created."
            )

        next_num = ticket_settings.start_number
        for t in tickets:
            try:
                num = int(str(t["ticket_id"]).split("-")[-1])
                next_num = max(next_num, num + 1)
            except ValueError:
                continue

        new_ticket = {
            "ticket_id": f"INC-{next_num}",
            "employee_id": emp_id,
            "category": category,
            "title": title.strip(),
            "description": description.strip(),
            "priority": priority or ticket_settings.default_priority,
            "status": "Open",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        tickets.append(new_ticket)
        _save_json_atomic(tickets_path, tickets)

        return (
            f"[CREATED] Ticket {new_ticket['ticket_id']} opened for {emp_id} "
            f"({category}, Priority: {priority}, Status: Open)."
        )
    except DataFileError as exc:
        return f"[ERROR] Cannot create ticket: {exc}"
    except OSError as exc:
        return f"[ERROR] Cannot save ticket: {exc}"
    except Exception as exc:
        return f"[ERROR] Ticket creation failed: {exc}"


# List of all tool objects exposed to the basic LangChain tool-calling example.
TOOLS = [search_knowledge_base, lookup_tickets, create_ticket]
