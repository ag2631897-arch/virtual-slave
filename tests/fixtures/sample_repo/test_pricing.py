"""Failing test fixture for Phase 3 demo and evals."""

from __future__ import annotations

from pricing import total_with_tax


def test_total_with_tax() -> None:
    assert total_with_tax(100.0, 0.1) == 110.0
    assert total_with_tax(50.0, 0.2) == 60.0
