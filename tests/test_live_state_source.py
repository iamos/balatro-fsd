"""CI unittest discovery wrapper for ``tests/unit/test_live_state_source.py``.

CI runs ``python -m unittest discover -s tests/unit -p "test_*.py"``; the
specified test path ``tests/test_live_state_source.py`` lives outside that
discovery root, so import its TestCase classes here to ensure execution when
invoked directly as well.
"""

from __future__ import annotations

from tests.unit.test_live_state_source import (
    LiveStateInFlightHookTest,
    LiveStatePhaseTransitionIntegrationTest,
    LiveStateSourceTest,
)

__all__ = [
    "LiveStateInFlightHookTest",
    "LiveStatePhaseTransitionIntegrationTest",
    "LiveStateSourceTest",
]
