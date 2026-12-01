"""Build a dispatcher by mode name (used by the fleet manager and the scripts)."""

from __future__ import annotations

from openfleet.dispatch.interface import Dispatcher

MODES = ("baseline", "ai", "nearest", "hungarian", "hungarian_oppcharge")


def make_dispatcher(mode: str, **kwargs) -> Dispatcher:
    """`baseline` (FIFO + nearest robot), `ai` (learned, ONNX), `nearest`, `hungarian`,
    `hungarian_oppcharge`. Extra keyword arguments go to the dispatcher's constructor."""
    from openfleet.dispatch import ai, baselines

    classes = {
        "baseline": baselines.FifoNearestDispatcher,
        "ai": ai.AIDispatcher,
        "nearest": baselines.NearestTaskDispatcher,
        "hungarian": baselines.HungarianDispatcher,
        "hungarian_oppcharge": baselines.HungarianOpportunityDispatcher,
    }
    if mode not in classes:
        raise ValueError(f"unknown dispatcher mode {mode!r}; choose one of {', '.join(MODES)}")
    return classes[mode](**kwargs)
