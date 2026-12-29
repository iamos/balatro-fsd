"""CI unittest discovery wrapper for ``tests/test_phase_state_machine.py``.

CI runs ``python -m unittest discover -s tests/unit -p "test_*.py"``; the
specified test path ``tests/test_phase_state_machine.py`` lives outside that
discovery root, so import its TestCase classes here to ensure execution.
"""

from __future__ import annotations

from tests.test_phase_state_machine import (
    InFlightTransitionTest,
    NormalizeSessionPhaseTest,
    PhaseTransitionValidationTest,
    SessionPhaseEnumTest,
    TransientPhaseMismatchTest,
)

__all__ = [
    "InFlightTransitionTest",
    "NormalizeSessionPhaseTest",
    "PhaseTransitionValidationTest",
    "SessionPhaseEnumTest",
    "TransientPhaseMismatchTest",
]
