"""Tools that read and write the local knowledge base, ticket, and employee data.

Each public tool returns a plain string. Problems such as missing files return a
string starting with "[ERROR]" instead of crashing the app.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from config import AppConfig, load_config, resolve_path
from logger import get_logger

logger = get_logger("tool")


class DataFileError(RuntimeError):
    """Raised when a data file is missing, unreadable, or malformed."""


_CONFIG: AppConfig | None = None


def configure_tools(config: AppConfig | None = None) -> AppConfig:
    """Set the config used by tools (also useful for isolated tests)."""
    global _CONFIG
    _CONFIG = config or load_config()
    logger.debug("Tool configuration updated")
    return _CONFIG


def get_config() -> AppConfig:
    """Return the active config, loading config.yaml on first use."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
        logger.debug("Tool configuration loaded lazily")
    return _CONFIG


def _storage_path(attribute: str) -> Path:
    """Resolve one configured storage path such as tickets_path."""
    return resolve_path(getattr(get_config().storage, attribute))


def _load_json(path: Path, *, required: bool = True) -> list[dict]:
    """Load a JSON list file and raise DataFileError if it cannot be used."""
    if not path.exists():
        if required:
            raise DataFileError(f"Data file not found: {path}")
        return []

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise DataFileError(f"Invalid JSON in '{path}': {exc}") from exc
    except OSError as exc:
        raise DataFileError(f"Could not read '{path}': {exc}") from exc

    if not isinstance(data, list):
        raise DataFileError(f"Expected a JSON list in '{path}'.")
    return data


def _load_employees() -> list[dict]:
    """Load employee records from the configured CSV file."""
    employees_path = _storage_path("employees_path")
    if not employees_path.exists():
        raise DataFileError(f"Employee data file not found: {employees_path}")

    try:
        with employees_path.open("r", encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))
    except OSError as exc:
        raise DataFileError(f"Could not read '{employees_path}': {exc}") from exc


def _find_employee(employee_id: str) -> dict | None:
    """Return the employee record matching employee_id, or None."""
    wanted_id = employee_id.strip().upper()
    for employee in _load_employees():
        if employee["employee_id"].upper() == wanted_id:
            return employee
    return None


def _normalize_ticket_id(ticket_id: str) -> str:
    """Normalize IDs so INC2001, inc-2001, and INC-2001 all become INC-2001."""
    normalized = ticket_id.strip().upper().replace(" ", "").replace("_", "-")
    if normalized.startswith("INC") and "-" not in normalized:
        normalized = f"INC-{normalized[3:]}"
    return normalized


def _find_ticket(tickets: list[dict], ticket_id: str) -> dict | None:
    """Find one ticket by its ID after normalizing both sides."""
    wanted_id = _normalize_ticket_id(ticket_id)
    for ticket in tickets:
        if _normalize_ticket_id(ticket["ticket_id"]) == wanted_id:
            return ticket
    return None


def _find_duplicate_ticket(
    tickets: list[dict],
    employee_id: str,
    category: str,
    duplicate_statuses: set[str],
) -> dict | None:
    """Return an active ticket in the same category for this employee, if any."""
    for ticket in tickets:
        same_employee = ticket["employee_id"].upper() == employee_id
        same_category = ticket["category"].lower() == category.lower()
        is_active = ticket["status"] in duplicate_statuses
        if same_employee and same_category and is_active:
            return ticket
    return None


def _next_ticket_number(tickets: list[dict], start_number: int) -> int:
    """Find the next unused ticket number."""
    next_number = start_number
    for ticket in tickets:
        try:
            number = int(str(ticket["ticket_id"]).split("-")[-1])
        except ValueError:
            continue
        if number >= next_number:
            next_number = number + 1
    return next_number


def _score_article(article: dict, terms: list[str]) -> int:
    """Count how many times the search terms appear in one knowledge-base article."""
    text = (
        f"{article.get('title', '')} {article.get('category', '')} "
        f"{article.get('steps', '')}"
    ).lower()
    score = 0
    for term in terms:
        score += text.count(term)
    return score


def _save_json_atomic(path: Path, data: list[dict]) -> None:
    """Write JSON to a temp file first, then safely replace the original."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
        os.replace(tmp_path, path)
    except OSError as exc:
        raise DataFileError(f"Could not save '{path}': {exc}") from exc


@tool
def search_knowledge_base(query: str) -> str:
    """Search the local IT knowledge base for troubleshooting articles and runbooks."""
    logger.debug("search_knowledge_base called with query=%r", query)
    try:
        config = get_config()
        articles = _load_json(_storage_path("knowledge_base_path"))

        min_term_length = config.knowledge_base.min_term_length
        terms = [word.lower() for word in query.split() if len(word) >= min_term_length]

        scored_articles: list[tuple[int, dict]] = []
        for article in articles:
            score = _score_article(article, terms)
            if score > 0:
                scored_articles.append((score, article))

        scored_articles.sort(key=lambda item: item[0], reverse=True)
        if not scored_articles:
            logger.info("search_knowledge_base found no matching articles")
            return "[KB] No matching knowledge base articles found."

        selected = scored_articles[: config.knowledge_base.top_k]
        logger.info("search_knowledge_base matched %d article(s)", len(selected))

        lines = []
        for _, article in selected:
            lines.append(
                f"[KB:{article['id']}] {article['title']} "
                f"({article['category']}): {article['steps']}"
            )
        return "\n".join(lines)

    except DataFileError as exc:
        logger.warning("Knowledge base unavailable: %s", exc)
        logger.debug("Knowledge base file error details", exc_info=True)
        return f"[ERROR] Knowledge base unavailable: {exc}"
    except Exception as exc:
        logger.error("Knowledge base search failed: %s", exc)
        logger.debug("Knowledge base search error details", exc_info=True)
        return f"[ERROR] Knowledge base search failed: {exc}"


@tool
def lookup_tickets(employee_id: str | None = None, ticket_id: str | None = None) -> str:
    """Look up IT support tickets by ticket ID or by employee ID.

    A ticket_id lookup does not require an employee_id; the employee is found
    from the matching ticket record.
    """
    logger.debug(
        "lookup_tickets called with employee_id=%r ticket_id=%r",
        employee_id,
        ticket_id,
    )
    try:
        tickets = _load_json(_storage_path("tickets_path"))
        emp_id = (employee_id or "").strip().upper()

        if ticket_id:
            target_ticket_id = _normalize_ticket_id(ticket_id)
            matched_ticket = _find_ticket(tickets, target_ticket_id)

            if matched_ticket:
                # Ticket IDs are unique, so use the owner from the ticket itself.
                matches = [matched_ticket]
                emp_id = matched_ticket["employee_id"].strip().upper()
            else:
                matches = []
                if not emp_id:
                    logger.info(
                        "lookup_tickets found no match for ticket_id=%s",
                        target_ticket_id,
                    )
                    return f"[TICKET] No matching ticket found for {target_ticket_id}."
        elif emp_id:
            matches = [
                ticket
                for ticket in tickets
                if ticket["employee_id"].upper() == emp_id
            ]
        else:
            return "[ERROR] Provide an employee_id or ticket_id to look up tickets."

        employee = _find_employee(emp_id) if emp_id else None
        if employee:
            emp_summary = (
                f"[EMPLOYEE] {employee['name']} ({employee['employee_id']}, "
                f"{employee['department']}, {employee['device']})"
            )
        else:
            emp_summary = f"[EMPLOYEE] Profile not found for {emp_id}."

        if not matches:
            logger.info("lookup_tickets found no tickets for employee_id=%s", emp_id)
            return f"{emp_summary}\n[TICKET] No matching tickets found."

        logger.info(
            "lookup_tickets returned %d ticket(s) for employee_id=%s",
            len(matches),
            emp_id,
        )
        ticket_lines = []
        for ticket in matches:
            ticket_lines.append(
                f"[TICKET:{ticket['ticket_id']}] {ticket['title']} | "
                f"Category: {ticket['category']} | Priority: {ticket['priority']} | "
                f"Status: {ticket['status']}"
            )
        return "\n".join([emp_summary, *ticket_lines])

    except DataFileError as exc:
        logger.warning("Ticket lookup data unavailable: %s", exc)
        logger.debug("Ticket lookup file error details", exc_info=True)
        return f"[ERROR] Ticket lookup data unavailable: {exc}"
    except Exception as exc:
        logger.error("Ticket lookup failed: %s", exc)
        logger.debug("Ticket lookup error details", exc_info=True)
        return f"[ERROR] Ticket lookup failed: {exc}"


@tool
def create_ticket(
    employee_id: str,
    category: Literal["VPN", "Hardware", "Identity", "Software", "Other"],
    title: str,
    description: str,
    priority: Literal["Low", "Medium", "High"] = "Medium",
) -> str:
    """Create a new IT support ticket after validating fields and checking duplicates."""
    logger.debug(
        "create_ticket called employee_id=%r category=%r priority=%r",
        employee_id,
        category,
        priority,
    )
    try:
        config = get_config()
        emp_id = employee_id.strip().upper()

        if not _find_employee(emp_id):
            logger.warning("create_ticket rejected unknown employee_id=%s", emp_id)
            return (
                f"[ERROR] Cannot create ticket: unknown employee_id '{emp_id}'. "
                "Ask the user to verify their ID."
            )

        ticket_settings = config.tickets
        title_too_short = len(title.strip()) < ticket_settings.min_title_length
        description_too_short = (
            len(description.strip()) < ticket_settings.min_description_length
        )
        if title_too_short or description_too_short:
            logger.warning(
                "create_ticket rejected invalid title/description for employee_id=%s",
                emp_id,
            )
            return (
                "[ERROR] Cannot create ticket: provide a clearer title and "
                "issue description."
            )

        tickets_path = _storage_path("tickets_path")
        tickets = _load_json(tickets_path)

        duplicate = _find_duplicate_ticket(
            tickets,
            emp_id,
            category,
            set(ticket_settings.duplicate_statuses),
        )
        if duplicate:
            logger.info(
                "create_ticket blocked duplicate ticket_id=%s category=%s employee_id=%s",
                duplicate["ticket_id"],
                category,
                emp_id,
            )
            return (
                f"[DUPLICATE] Active {category} ticket already exists: "
                f"{duplicate['ticket_id']} ({duplicate['title']}, "
                f"Status: {duplicate['status']}). No new ticket created."
            )

        next_number = _next_ticket_number(tickets, ticket_settings.start_number)
        new_ticket = {
            "ticket_id": f"INC-{next_number}",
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

        logger.info(
            "create_ticket created ticket_id=%s for employee_id=%s category=%s",
            new_ticket["ticket_id"],
            emp_id,
            category,
        )
        return (
            f"[CREATED] Ticket {new_ticket['ticket_id']} opened for {emp_id} "
            f"({category}, Priority: {priority}, Status: Open)."
        )

    except DataFileError as exc:
        logger.error("Cannot create ticket: %s", exc)
        logger.debug("Ticket creation file error details", exc_info=True)
        return f"[ERROR] Cannot create ticket: {exc}"
    except OSError as exc:
        logger.error("Cannot save ticket: %s", exc)
        logger.debug("Ticket save error details", exc_info=True)
        return f"[ERROR] Cannot save ticket: {exc}"
    except Exception as exc:
        logger.error("Ticket creation failed: %s", exc)
        logger.debug("Ticket creation error details", exc_info=True)
        return f"[ERROR] Ticket creation failed: {exc}"


# All tools exposed to the simple LangChain tool-calling example.
TOOLS = [search_knowledge_base, lookup_tickets, create_ticket]
