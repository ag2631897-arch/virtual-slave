"""Tiny sample module with a deliberate bug for Phase 3 demo and evals."""

from __future__ import annotations


def total_with_tax(subtotal: float, tax_rate: float) -> float:
    """Return subtotal plus tax_rate * subtotal, rounded to 2 decimal places."""
    # Deliberate bug: subtracts tax instead of adding it.
    return round(subtotal * (1 - tax_rate), 2)
