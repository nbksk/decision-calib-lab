"""Enforce the additional diagnostic spending ceiling transactionally."""

import sqlite3
from pathlib import Path
from typing import Final
from uuid import uuid4

from decision_calib_lab.config import RESULTS_DIR
from decision_calib_lab.cost import MICRO
from decision_calib_lab.result import Err, Ok, Result
from decision_calib_lab.runners.spend import current, transact

DIAG_LIMIT: Final = 300 * MICRO
DIAG_LEDGER: Final = RESULTS_DIR / "c-diagnostic-spend.sqlite3"


def reserve_diagnostic(path: Path, amount: int) -> Result[str, str]:
    """Reserve against the shared diagnostic ceiling before transport.

    This ledger supplements the global ledger used by the SDK client.
    Failed or interrupted requests retain their reservation.
    """
    ticket = uuid4().hex
    return transact(path, lambda conn: insert_diagnostic(conn, ticket, amount))


def insert_diagnostic(
    conn: sqlite3.Connection, ticket: str, amount: int
) -> Result[str, str]:
    """Check the diagnostic limit under the SQLite write lock.

    The sum includes settled charges and outstanding reservations.
    Insert only when the full next reservation fits.
    """
    if amount <= 0 or current(conn) + amount > DIAG_LIMIT:
        return Err("Diagnostic 300 JPY limit reached")
    conn.execute(
        "INSERT INTO charges (ticket, reserved) VALUES (?, ?)", (ticket, amount)
    )
    return Ok(ticket)
