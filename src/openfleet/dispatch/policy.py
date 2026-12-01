"""The learned scoring policy as a flat parameter vector (numpy only).

Residual policy: a transparent prior rule (short approach, then age and priority) plus a
small neural correction, both optimised together by the evolution strategy in
`scripts/train_dispatch.py`. One shared network scores every candidate order, so the
policy does not depend on queue order or fleet size.

    task logit_i = prior · cand_i + net_c(cand_i, global)
    charge logit = prior_charge(soc, has_work) + net_o(global, has_work, best task)[0]
    wait logit   = prior_wait(has_work)        + net_o(global, has_work, best task)[1]

`train_dispatch.py` exports exactly this computation to ONNX.
"""

from __future__ import annotations

import numpy as np

from openfleet.dispatch import features as ft

HIDDEN = 16
CAND_INPUTS = ft.F - 1 + ft.G  # candidate features without the "valid" flag + global
OTHER_INPUTS = ft.G + 2

# Prior weights over the candidate features (see features.encode for the order).
PRIOR_CANDIDATE = np.zeros(ft.F)
PRIOR_CANDIDATE[1] = -2.0  # approach distance
PRIOR_CANDIDATE[2] = -0.5  # loaded distance
PRIOR_CANDIDATE[3] = 0.6  # age
PRIOR_CANDIDATE[4] = 0.4  # high priority
PRIOR_CANDIDATE[5] = 1.0  # urgent
# charge: base logit with work, slope below 30 % SOC, slope and SOC target without work; wait with work
PRIOR_OTHER = np.array([-6.0, 100.0, 8.0, 0.5, -5.0])
PRIOR_OTHER_SCALE = np.array([4.0, 40.0, 8.0, 0.5, 4.0])
# Step-size preconditioning: effective weight = scale x optimisation variable.
PRIOR_CANDIDATE_SCALE = 2.0
OUTPUT_SCALE = 3.0

SHAPES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("prior_c", (ft.F,)),
    ("prior_o", (len(PRIOR_OTHER),)),
    ("w1", (CAND_INPUTS, HIDDEN)),
    ("b1", (HIDDEN,)),
    ("w2", (HIDDEN, HIDDEN)),
    ("b2", (HIDDEN,)),
    ("w3", (HIDDEN,)),
    ("w4", (OTHER_INPUTS, HIDDEN)),
    ("b4", (HIDDEN,)),
    ("w5", (HIDDEN, 2)),
    ("b5", (2,)),
)
N_PARAMS = sum(int(np.prod(shape)) for _, shape in SHAPES)


def initial_parameters(seed: int = 0) -> np.ndarray:
    """Optimisation variables: zero prior offsets, random hidden layers, zero output layers."""
    rng = np.random.default_rng(seed)
    parts = []
    for name, shape in SHAPES:
        if name in ("w1", "w2", "w4"):
            parts.append(rng.normal(0.0, 1.0 / np.sqrt(shape[0]), size=shape).ravel())
        else:
            parts.append(np.zeros(int(np.prod(shape))))
    return np.concatenate(parts)


def unpack(theta: np.ndarray) -> dict[str, np.ndarray]:
    """Flat optimisation vector -> named weights (priors are stored as scaled offsets)."""
    weights, offset = {}, 0
    for name, shape in SHAPES:
        size = int(np.prod(shape))
        weights[name] = theta[offset : offset + size].reshape(shape)
        offset += size
    if offset != theta.size:
        raise ValueError(f"expected {offset} parameters, got {theta.size}")
    weights["prior_c"] = PRIOR_CANDIDATE + PRIOR_CANDIDATE_SCALE * weights["prior_c"]
    weights["prior_o"] = PRIOR_OTHER + PRIOR_OTHER_SCALE * weights["prior_o"]
    for name in ("w3", "w5", "b5"):
        weights[name] = OUTPUT_SCALE * weights[name]
    return weights


class NumpyPolicy:
    """Callable obs -> logits, equivalent to the exported ONNX graph."""

    def __init__(self, theta: np.ndarray):
        self.w = {k: v.astype(np.float32) for k, v in unpack(np.asarray(theta, float)).items()}
        self._x = np.empty((ft.K, CAND_INPUTS), np.float32)
        self._o = np.empty(OTHER_INPUTS, np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        w = self.w
        rows = obs[: ft.K * ft.F].reshape(ft.K, ft.F)
        context = obs[ft.K * ft.F :]
        x = self._x
        x[:, : ft.F - 1] = rows[:, 1:]
        x[:, ft.F - 1 :] = context
        hidden = np.tanh(x @ w["w1"] + w["b1"])
        hidden = np.tanh(hidden @ w["w2"] + w["b2"])
        scores = rows @ w["prior_c"] + hidden @ w["w3"]
        valid = rows[:, 0]
        has_work = float(valid[0])
        best = float(np.max(scores + (valid - 1.0) * 1e4)) if has_work else 0.0
        other = self._o
        other[: ft.G] = context
        other[ft.G] = has_work
        other[ft.G + 1] = best / 4.0
        out = np.tanh(other @ w["w4"] + w["b4"]) @ w["w5"] + w["b5"]
        base, low_slope, idle_slope, idle_target, wait_busy = w["prior_o"]
        soc = float(context[0])
        out[0] += has_work * (base + low_slope * max(0.3 - soc, 0.0)) + (1.0 - has_work) * idle_slope * (
            idle_target - soc
        )
        out[1] += has_work * wait_busy
        logits = np.empty(ft.N_ACTIONS, np.float32)
        logits[: ft.K] = scores
        logits[ft.K :] = out
        return logits


class PriorPolicy(NumpyPolicy):
    """The hand-written prior alone (benchmark ablation: what did learning add?)."""

    def __init__(self):
        theta = initial_parameters()
        super().__init__(theta)
