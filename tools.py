from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KB_PATH = DATA_DIR / "knowledge_base.json"
TICKETS_PATH = DATA_DIR / "tickets.json"
EMPLOYEES_PATH = DATA_DIR / "employees.json"


def _load_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json_atomic(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


@tool
def search_knowledge_base(query: str) -> str:
    """Search the local IT knowledge base for troubleshooting articles and runbooks."""
    articles = _load_json(KB_PATH)
    terms = [t.lower() for t in query.split() if len(t) > 2]
    scored: list[tuple[int, dict]] = []

    for article in articles:
        haystack = f"{article.get('title', '')} {article.get('category', '')} {article.get('steps', '')}".lower()
        score = sum(haystack.count(term) for term in terms)
        if score > 0:
            scored.append((score, article))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return "[KB] No matching knowledge base articles found."

    lines = []
    for _, art in scored[:3]:
        lines.append(
            f"[KB:{art['id']}] {art['title']} ({art['category']}): {art['steps']}"
        )
    return "\n".join(lines)


@tool
def lookup_tickets(employee_id: str, ticket_id: str | None = None) -> str:
    """Look up an employee profile and existing IT support tickets from local storage."""
    emp_id = employee_id.strip().upper()
    employees = _load_json(EMPLOYEES_PATH)
    employee = next((e for e in employees if e["employee_id"].upper() == emp_id), None)

    tickets = _load_json(TICKETS_PATH)
    matches = [t for t in tickets if t["employee_id"].upper() == emp_id]
    if ticket_id:
        matches = [t for t in matches if t["ticket_id"].upper() == ticket_id.strip().upper()]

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
    employees = _load_json(EMPLOYEES_PATH)
    if not any(e["employee_id"].upper() == emp_id for e in employees):
        return f"[ERROR] Cannot create ticket: unknown employee_id '{emp_id}'. Ask the user to verify their ID."

    if len(title.strip()) < 4 or len(description.strip()) < 8:
        return "[ERROR] Cannot create ticket: provide a clearer title and issue description."

    tickets = _load_json(TICKETS_PATH)

    # Duplicate check: avoid opening a second active ticket in the same category for the same user.
    duplicate = next(
        (
            t for t in tickets
            if t["employee_id"].upper() == emp_id
            and t["category"].lower() == category.lower()
            and t["status"] in {"Open", "In Progress"}
        ),
        None,
    )
    if duplicate:
        return (
            f"[DUPLICATE] Active {category} ticket already exists: {duplicate['ticket_id']} "
            f"({duplicate['title']}, Status: {duplicate['status']}). No new ticket created."
        )

    next_num = 2001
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
        "priority": priority,
        "status": "Open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets.append(new_ticket)
    _save_json_atomic(TICKETS_PATH, tickets)

    return (
        f"[CREATED] Ticket {new_ticket['ticket_id']} opened for {emp_id} "
        f"({category}, Priority: {priority}, Status: Open)."
    )


TOOLS = [search_knowledge_base, lookup_tickets, create_ticket]

