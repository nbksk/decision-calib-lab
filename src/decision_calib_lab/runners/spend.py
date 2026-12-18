"""Persist spending reservations and settlements in a shared SQLite ledger."""

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable, cast
from uuid import uuid4

from decision_calib_lab.config import MAX_SPEND_JPY
from decision_calib_lab.cost import MICRO
from decision_calib_lab.result import Err, Ok, Result

LIMIT: int = MAX_SPEND_JPY * MICRO
SCHEMA = """
CREATE TABLE IF NOT EXISTS charges (
    ticket TEXT PRIMARY KEY,
    reserved INTEGER NOT NULL CHECK (reserved > 0),
    actual INTEGER CHECK (actual >= 0)
)
"""


def current(connection: sqlite3.Connection) -> int:
    """Read the sum of settled charges and outstanding reservations.

    SQLite computes the aggregate inside the caller's transaction.
    Unsettled calls retain their full reserved amount.
    """
    row = cast(
        tuple[int],
        connection.execute(
            "SELECT COALESCE(SUM(COALESCE(actual, reserved)), 0) FROM charges"
        ).fetchone(),
    )
    return row[0]


def transact(
    path: Path, operation: Callable[[sqlite3.Connection], Result[str, str]]
) -> Result[str, str]:
    """Serialize ledger updates under a durable write transaction.

    The database lock covers the limit check and reservation insertion.
    Database failures prevent the caller from sending the request.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=30)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(SCHEMA)
            return operation(connection)
    except (OSError, sqlite3.Error):
        return Err("Spending ledger unavailable")


def reserve(path: Path, amount: int) -> Result[str, str]:
    """Reserve a unique ticket before sending a request.

    Failed and interrupted attempts retain their full reservation.
    The limit is checked while holding the database write lock.
    """
    ticket = uuid4().hex
    return transact(path, lambda connection: insert(connection, ticket, amount))


def insert(
    connection: sqlite3.Connection, ticket: str, amount: int
) -> Result[str, str]:
    """Insert a reservation only when it fits the cumulative limit.

    Include both settled charges and outstanding reservations.
    The caller holds the database write transaction throughout.
    """
    if amount <= 0 or current(connection) + amount > LIMIT:
        return Err("Maximum cumulative spending reservation exceeded")
    connection.execute(
        "INSERT INTO charges (ticket, reserved) VALUES (?, ?)", (ticket, amount)
    )
    return Ok(ticket)


def settle(path: Path, ticket: str, amount: int) -> Result[str, str]:
    """Replace a reservation with measured usage while retaining its audit."""
    return transact(path, lambda connection: update_charge(connection, ticket, amount))


def update_charge(
    connection: sqlite3.Connection, ticket: str, amount: int
) -> Result[str, str]:
    """Settle an outstanding ticket once, including any measured excess.

    An excess remains recorded and prevents further reservations once the
    cumulative limit is reached. Unknown tickets cannot be settled.
    """
    if amount < 0:
        return Err("Invalid spending settlement")
    changed = connection.execute(
        "UPDATE charges SET actual = ? WHERE ticket = ? AND actual IS NULL",
        (amount, ticket),
    ).rowcount
    return Ok(ticket) if changed == 1 else Err("Invalid spending settlement")


def balance(path: Path) -> Result[int, str]:
    """Read an informational snapshot without creating a database.

    Live operations recheck the limit within a write transaction.
    Missing ledgers represent zero reservations.
    """
    if not path.exists():
        return Ok(0)
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as connection:
            return Ok(current(connection))
    except (OSError, sqlite3.Error):
        return Err("Spending ledger unavailable")
