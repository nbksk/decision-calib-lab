"""Represent successful and failed pure computations."""

from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

T = TypeVar("T", covariant=True)
E = TypeVar("E", covariant=True)


@dataclass(frozen=True)
class Ok(Generic[T]):
    """Carry a successful value."""

    value: T


@dataclass(frozen=True)
class Err(Generic[E]):
    """Carry a failure description."""

    error: E


Result: TypeAlias = Ok[T] | Err[E]
