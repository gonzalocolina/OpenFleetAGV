"""Learned dispatcher: runs the ONNX policy with onnxruntime (no torch at runtime)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from openfleet.dispatch import features as ft
from openfleet.dispatch.interface import Decision, DispatchState

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "dispatch"


def resolve_model_dir() -> Path:
    """The checked-in model, or `$OPENFLEET_DISPATCH_MODEL_DIR` (to evaluate a candidate without replacing it)."""
    env = os.environ.get("OPENFLEET_DISPATCH_MODEL_DIR")
    return Path(env) if env else DEFAULT_MODEL_DIR


MODEL_FILE = "dispatch_policy.onnx"
METADATA_FILE = "dispatch_policy.json"


def _onnx_infer(model_dir: Path) -> Callable[[np.ndarray], np.ndarray]:
    import onnxruntime as ort

    meta_path = model_dir / METADATA_FILE
    model_path = model_dir / MODEL_FILE
    if not model_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"dispatch model not found in {model_dir} (run scripts/train_dispatch.py)")
    meta = json.loads(meta_path.read_text())
    expected = {"feature_version": ft.FEATURE_VERSION, "k": ft.K, "obs_dim": ft.OBS_DIM}
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"dispatch model {key}={meta.get(key)} does not match the code ({value})")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def infer(obs: np.ndarray) -> np.ndarray:
        return session.run(["logits"], {"obs": obs[None, :]})[0][0]

    return infer


class AIDispatcher:
    """Each idle robot in turn picks a task, a charger or waits, using the learned scores.

    Robots with the shortest approach to an open order choose first; robots with a high
    predicted failure risk choose last. Safety rules (compatibility, battery reserve,
    forced charging, no starvation) are enforced by the action mask, not learned.
    """

    name = "ai"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        infer: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        """`infer` maps one observation to action logits (used to validate during training)."""
        self._infer = infer or _onnx_infer(Path(model_dir) if model_dir else resolve_model_dir())

    def decide(self, state: DispatchState) -> list[Decision]:
        ctx = ft.DispatchContext(state)
        while True:
            order = ctx.order()
            if not order:
                return ctx.decisions
            robot_id = order[0]
            obs, mask, candidates = ft.encode(ctx, robot_id)
            valid = np.flatnonzero(mask)
            if len(valid) == 1:
                action = int(valid[0])
            else:
                logits = self._infer(obs)
                action = int(np.argmax(np.where(mask, logits, -np.inf)))
            if ft.apply_action(ctx, robot_id, action, candidates).action == "wait":
                ctx.decisions[-1] = ctx.park_or_wait(robot_id)
