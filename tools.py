from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from config import AppConfig, load_config, resolve_path

CONFIG = load_config()


def configure_tools(config: AppConfig | None = None) -> AppConfig:
    """Replace the config used by tools (also useful for isolated tests)."""
    global CONFIG
    CONFIG = config or load_config()
    return CONFIG


def _storage_path(attribute: str) -> Path:
    return resolve_path(getattr(CONFIG.storage, attribute))


def _load_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_employees() -> list[dict]:
    """Load employee records from the configured CSV file."""
    employees_path = _storage_path("employees_path")
    if not employees_path.exists():
        return []
    with employees_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _find_employee(employee_id: str) -> dict | None:
    """Return the employee record matching employee_id, if it exists."""
    emp_id = employee_id.strip().upper()
    return next(
        (e for e in _load_employees() if e["employee_id"].upper() == emp_id),
        None,
    )


def _normalize_ticket_id(ticket_id: str) -> str:
    """Normalize ticket IDs so INC2001 and inc-2001 both match INC-2001."""
    normalized = ticket_id.strip().upper().replace(" ", "").replace("_", "-")
    if normalized.startswith("INC") and "-" not in normalized:
        normalized = f"INC-{normalized[3:]}"
    return normalized


def _save_json_atomic(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


@tool
def search_knowledge_base(query: str) -> str:
    """Search the local IT knowledge base for troubleshooting articles and runbooks."""
    articles = _load_json(_storage_path("knowledge_base_path"))
    min_term_length = CONFIG.knowledge_base.min_term_length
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
    for _, art in scored[: CONFIG.knowledge_base.top_k]:
        lines.append(
            f"[KB:{art['id']}] {art['title']} ({art['category']}): {art['steps']}"
        )
    return "\n".join(lines)


@tool
def lookup_tickets(employee_id: str | None = None, ticket_id: str | None = None) -> str:
    """Look up IT support tickets by ticket ID or by employee ID.

    A ticket_id lookup does not require an employee_id; the employee is resolved
    from the matching ticket record.
    """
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


@tool
def create_ticket(
    employee_id: str,
    category: Literal["VPN", "Hardware", "Identity", "Software", "Other"],
    title: str,
    description: str,
    priority: Literal["Low", "Medium", "High"] = "Medium",
) -> str:
    """Create a new IT support ticket after validating required fields and checking for duplicates."""
    emp_id = employee_id.strip().upper()
    if not _find_employee(emp_id):
        return f"[ERROR] Cannot create ticket: unknown employee_id '{emp_id}'. Ask the user to verify their ID."

    ticket_settings = CONFIG.tickets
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


TOOLS = [search_knowledge_base, lookup_tickets, create_ticket]
