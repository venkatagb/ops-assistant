"""Small logging wrapper around Python's built-in logging module.

Every log line has an optional timestamp, an aspect label (for example CONFIG,
TOOL, LLM, GRAPH, UI), a level (INFO, DEBUG, ...), and a message.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import TextIO

BASE_LOGGER_NAME = "ops_assistant"
DEFAULT_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"


class AppLogFormatter(logging.Formatter):
    """Format logs as: [datetime] [ASPECT] [LEVEL] message."""

    def __init__(
        self,
        include_datetime: bool = True,
        datetime_format: str = DEFAULT_DATETIME_FORMAT,
    ):
        super().__init__()
        self.include_datetime = include_datetime
        self.datetime_format = datetime_format

    def format(self, record: logging.LogRecord) -> str:
        """Build one readable log line."""
        parts: list[str] = []
        if self.include_datetime:
            timestamp = self.formatTime(record, self.datetime_format)
            parts.append(f"[{timestamp}]")

        # Loggers are named "ops_assistant.<aspect>", so the last part is the aspect.
        aspect = getattr(record, "aspect", record.name.split(".")[-1])
        parts.append(f"[{str(aspect).upper()}]")
        parts.append(f"[{record.levelname}]")
        parts.append(record.getMessage())
        return " ".join(parts)


def get_logger(aspect: str = "app") -> logging.Logger:
    """Return a logger for one aspect: config, tool, llm, graph, or ui."""
    return logging.getLogger(f"{BASE_LOGGER_NAME}.{aspect}")


def configure_logging(
    debug: bool = False,
    include_datetime: bool = True,
    stream: TextIO | None = None,
    force: bool = False,
) -> logging.Logger:
    """Set the log level, timestamp option, and output stream for the app."""
    base_logger = logging.getLogger(BASE_LOGGER_NAME)
    level = logging.DEBUG if debug else logging.INFO
    base_logger.setLevel(level)
    base_logger.propagate = False

    if force or not base_logger.handlers:
        for handler in list(base_logger.handlers):
            base_logger.removeHandler(handler)
            handler.close()
        handler = logging.StreamHandler(stream or sys.stderr)
        base_logger.addHandler(handler)

    for handler in base_logger.handlers:
        handler.setLevel(level)
        handler.setFormatter(AppLogFormatter(include_datetime=include_datetime))

    return base_logger


def parse_logging_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read --debug and --no-datetime while ignoring Streamlit's own arguments."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    parser.add_argument(
        "--no-datetime",
        action="store_true",
        help="Hide datetime stamps in log lines",
    )
    args, _ = parser.parse_known_args(argv)
    return args


def configure_logging_from_cli(
    argv: list[str] | None = None,
    stream: TextIO | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure logging from command-line flags such as --debug."""
    args = parse_logging_args(argv)
    return configure_logging(
        debug=args.debug,
        include_datetime=not args.no_datetime,
        stream=stream,
        force=force,
    )
