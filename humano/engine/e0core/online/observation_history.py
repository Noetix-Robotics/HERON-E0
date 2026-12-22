import os

DEFAULT_HISTORY_LEN = 10


def observation_history_length(*, enabled: bool | None = None) -> int:
    """Train-time proprio history length: 1 (default) or 10 when hist on.

    ``enabled=None`` reads ``HERON_E0_DISTILL_OBS_HIST`` (default off → K=1).
    Set ``HERON_E0_DISTILL_OBS_HIST=1`` for K=10.
    """
    if enabled is None:
        raw = os.environ.get("HERON_E0_DISTILL_OBS_HIST", "0").strip().lower()
        enabled = raw in ("1", "true", "yes", "on")
    return int(DEFAULT_HISTORY_LEN) if enabled else 1
