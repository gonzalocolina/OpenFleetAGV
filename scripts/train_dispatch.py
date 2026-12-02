"""Train the dispatching policy with an evolution strategy and export it to ONNX.

Why not step-wise policy gradients: decisions are irregularly spaced in time, the exogenous
random demand dominates the return, charging decisions pay off hours later and the KPIs
that matter (p95 lead time, SLA misses) are properties of a whole shift. An evolution
strategy (antithetic sampling, rank shaping, Adam; Salimans et al., 2017) optimises those
shift KPIs directly, and common random numbers (every candidate of a generation runs the
same workloads) remove most of the demand noise.

Fitness of a candidate = mean over training shifts of its KPIs relative to the strongest
hand-written reference (Hungarian assignment + opportunity charging) on the same shift.
Training, validation and test workloads use disjoint seed ranges.

Usage:  uv run --group train python scripts/train_dispatch.py [--max-minutes 30] [--seed 0]
        [--fidelity floor]

The shipped policy was trained at fidelity `abstract`. New runs default to `floor`,
so the waits, the queue behind a stall and the docking retries are part of the
shift the evolution strategy sees. Pass `--fidelity abstract` to reproduce the
old training plant.

The run stops on a wall-clock budget (the step size also decays with it), so a rerun is
seeded but not bit-identical: the number of generations depends on the machine and its load.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # one core per worker; must precede numpy

import multiprocessing as mp

import numpy as np

from openfleet.dispatch import features as ft
from openfleet.dispatch.ai import DEFAULT_MODEL_DIR, METADATA_FILE, MODEL_FILE, AIDispatcher
from openfleet.dispatch.baselines import HungarianOpportunityDispatcher
from openfleet.dispatch.fastsim import Scenario, run_shift, standard_scenarios
from openfleet.dispatch.policy import N_PARAMS, NumpyPolicy, initial_parameters, unpack

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "1.0.0"

TRAIN_SEED_BASE = 1_000_000
VALIDATION_SEED_BASE = 500_000
VALIDATION_SCENARIOS = (
    "light_4+2",
    "normal_4+2",
    "peak_4+2",
    "normal_3+1",
    "normal_6+2",
    "peak_8+3",
    "lowbatt_4+2",
)
VALIDATION_SEEDS = 4
TRAIN_EPISODE_SECONDS = 3 * 3600.0


def training_scenario(rng: np.random.Generator) -> Scenario:
    """Domain randomisation over fleet size, load level, time of day and battery state."""
    n_pallet = int(rng.integers(3, 10))
    n_cart = int(rng.integers(1, 4))
    load = float(rng.uniform(0.7, 1.35))  # relative to the calibrated "normal" load per robot
    low_battery = rng.random() < 0.4
    return Scenario(
        name="train",
        n_pallet=n_pallet,
        n_cart=n_cart,
        pallet_demand=load * n_pallet / 4.0 * float(rng.uniform(0.9, 1.1)),
        cart_demand=load * n_cart / 2.0 * float(rng.uniform(0.85, 1.1)),
        duration=TRAIN_EPISODE_SECONDS,
        soc_range=(0.18, 0.55) if low_battery else (0.3, 0.95),
        start_time=float(rng.uniform(0, 8 * 3600.0)),
    )


def fitness(metrics: dict, reference: dict) -> float:
    """Lower is better. 1.0 = as good as the reference on this shift."""

    def ratio(key: str, floor: float) -> float:
        return min((metrics[key] + floor) / (reference[key] + floor), 3.0)

    battery_debt = max(0.0, min(reference["mean_final_soc"], 0.55) - metrics["mean_final_soc"])
    return (
        0.35 * ratio("cost", 50.0)
        + 0.2 * ratio("mean_lead_s", 0.0)
        + 0.25 * ratio("p95_lead_s", 0.0)
        + 0.2 * ratio("sla_misses", 4.0)
        + 0.5 * battery_debt  # do not buy throughput by running the batteries down
        + 1.0 * metrics["stranded"]
    )


# ------------------------------------------------------------------ worker side
_FIDELITY = "floor"


def _init_worker(fidelity: str) -> None:
    global _FIDELITY
    _FIDELITY = fidelity


def _reference(case: tuple[Scenario, int]) -> dict:
    scenario, seed = case
    return run_shift(HungarianOpportunityDispatcher(), scenario, seed, fidelity=_FIDELITY)


def _evaluate(job: tuple[np.ndarray, list, list]) -> list[dict]:
    theta, cases, references = job
    dispatcher = AIDispatcher(infer=NumpyPolicy(theta))
    out = []
    for (scenario, seed), reference in zip(cases, references, strict=True):
        metrics = run_shift(dispatcher, scenario, seed, fidelity=_FIDELITY)
        metrics["fitness"] = fitness(metrics, reference)
        out.append(metrics)
    return out


class Validator:
    """Fixed full 8 h shifts that are never used to compute gradients."""

    def __init__(self, pool):
        scenarios = standard_scenarios()
        self.pool = pool
        self.cases = [
            (scenarios[name], VALIDATION_SEED_BASE + i)
            for name in VALIDATION_SCENARIOS
            for i in range(VALIDATION_SEEDS)
        ]
        self.references = pool.map(_reference, self.cases)

    def __call__(self, theta: np.ndarray) -> dict[str, float]:
        jobs = [(theta, [case], [ref]) for case, ref in zip(self.cases, self.references, strict=True)]
        results = [r[0] for r in self.pool.map(_evaluate, jobs)]

        def mean_ratio(key: str) -> float:
            return float(
                np.mean(
                    [r[key] / max(ref[key], 1e-9) for r, ref in zip(results, self.references, strict=True)]
                )
            )

        return {
            "fitness": float(np.mean([r["fitness"] for r in results])),
            "cost_ratio": mean_ratio("cost"),
            "lead_ratio": mean_ratio("mean_lead_s"),
            "p95_ratio": mean_ratio("p95_lead_s"),
            "sla_misses": float(np.mean([r["sla_misses"] for r in results])),
            "stranded": float(sum(r["stranded"] for r in results)),
        }


def export_onnx(theta: np.ndarray, path: Path) -> None:
    """Write the policy (same computation as `NumpyPolicy`) as an ONNX graph: obs -> logits."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = unpack(theta)
    nodes, initialisers = [], []

    def constant(name: str, value, dtype=np.float32) -> str:
        initialisers.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def node(op: str, inputs: list[str], output: str, **attributes) -> str:
        nodes.append(helper.make_node(op, inputs, [output], **attributes))
        return output

    def slice_(data: str, start: int, end: int, axis: int, output: str) -> str:
        bounds = [
            constant(f"{output}_{k}", [v], np.int64) for k, v in (("s", start), ("e", end), ("a", axis))
        ]
        return node("Slice", [data, *bounds], output)

    for name, value in w.items():
        if name == "prior_o":
            continue  # folded into scalar constants below
        constant(name, value if value.ndim != 1 or name not in ("prior_c", "w3") else value[:, None])
    split = ft.K * ft.F
    rows = node(
        "Reshape",
        [slice_("obs", 0, split, 1, "flat"), constant("rows_shape", [-1, ft.K, ft.F], np.int64)],
        "rows",
    )
    context = slice_("obs", split, ft.OBS_DIM, 1, "context")
    valid = slice_(rows, 0, 1, 2, "valid")
    candidate = slice_(rows, 1, ft.F, 2, "candidate")
    tiled = node(
        "Expand",
        [
            node("Unsqueeze", [context, constant("axis1", [1], np.int64)], "context_1"),
            node(
                "Concat",
                [
                    node("Shape", [valid], "batch_k", start=0, end=2),
                    constant("g_dim", [ft.G], np.int64),
                ],
                "tile_shape",
                axis=0,
            ),
        ],
        "tiled",
    )
    x = node("Concat", [candidate, tiled], "x", axis=2)
    h1 = node("Tanh", [node("Add", [node("MatMul", [x, "w1"], "m1"), "b1"], "a1")], "h1")
    h2 = node("Tanh", [node("Add", [node("MatMul", [h1, "w2"], "m2"), "b2"], "a2")], "h2")
    scores_3d = node(
        "Add",
        [node("MatMul", [rows, "prior_c"], "prior_s"), node("MatMul", [h2, "w3"], "res_s")],
        "scores_3d",
    )
    last = constant("last_axis", [2], np.int64)
    scores = node("Squeeze", [scores_3d, last], "scores")
    valid_2d = node("Squeeze", [valid, last], "valid_2d")
    has_work = slice_(valid_2d, 0, 1, 1, "has_work")
    penalised = node(
        "Add",
        [
            scores,
            node(
                "Mul", [node("Sub", [valid_2d, constant("one", 1.0)], "vm1"), constant("big", 1e4)], "penalty"
            ),
        ],
        "penalised",
    )
    best = node("ReduceMax", [penalised], "best_raw", axes=[1], keepdims=1)
    best = node("Mul", [node("Mul", [best, has_work], "best_work"), constant("quarter", 0.25)], "best")
    other = node("Concat", [context, has_work, best], "other", axis=1)
    h4 = node("Tanh", [node("Add", [node("MatMul", [other, "w4"], "m4"), "b4"], "a4")], "h4")
    out = node("Add", [node("MatMul", [h4, "w5"], "m5"), "b5"], "net_out")
    base, low_slope, idle_slope, idle_target, wait_busy = (float(v) for v in w["prior_o"])
    soc = slice_(context, 0, 1, 1, "soc")
    low = node("Relu", [node("Sub", [constant("thirty", 0.3), soc], "below")], "low")
    with_work = node(
        "Mul",
        [
            has_work,
            node(
                "Add",
                [node("Mul", [low, constant("low_slope", low_slope)], "ls"), constant("base", base)],
                "bw",
            ),
        ],
        "with_work",
    )
    idle = node(
        "Mul",
        [
            node("Sub", [constant("one_i", 1.0), has_work], "no_work"),
            node(
                "Mul",
                [
                    node("Sub", [constant("idle_target", idle_target), soc], "gap"),
                    constant("idle_slope", idle_slope),
                ],
                "idle_pull",
            ),
        ],
        "idle",
    )
    prior_charge = node("Add", [with_work, idle], "prior_charge")
    prior_wait = node("Mul", [has_work, constant("wait_busy", wait_busy)], "prior_wait")
    prior_other = node("Concat", [prior_charge, prior_wait], "prior_other", axis=1)
    other_logits = node("Add", [out, prior_other], "other_logits")
    node("Concat", [scores, other_logits], "logits", axis=1)
    graph = helper.make_graph(
        nodes,
        "openfleet_dispatch_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, ["batch", ft.OBS_DIM])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", ft.N_ACTIONS])],
        initialisers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def verify_onnx(theta: np.ndarray, path: Path) -> None:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    sample = rng.uniform(-1, 1, size=(64, ft.OBS_DIM)).astype(np.float32)
    for i, row in enumerate(sample):  # realistic "valid" flags: the first n candidates exist
        n = i % (ft.K + 1)
        row[0 : ft.K * ft.F : ft.F] = (np.arange(ft.K) < n).astype(np.float32)
    policy = NumpyPolicy(theta)
    expected = np.stack([policy(row) for row in sample])
    got = session.run(["logits"], {"obs": sample})[0]
    if not np.allclose(expected, got, atol=1e-3):
        raise RuntimeError(f"ONNX differs from the numpy policy by {np.abs(expected - got).max()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=400)
    parser.add_argument("--max-minutes", type=float, default=30.0)
    parser.add_argument("--pairs", type=int, default=20, help="antithetic pairs per generation")
    parser.add_argument("--cases", type=int, default=8, help="training shifts per candidate")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--fidelity",
        default="floor",
        choices=["abstract", "floor"],
        help="abstract: the plant the shipped policy was trained on; floor: stalls and docking retries",
    )
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--eval-every", type=int, default=6)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "dispatch")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)
    log_file = (args.run_dir / "train.log").open("w")

    def log(message: str) -> None:
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    rng = np.random.default_rng(args.seed)
    theta = initial_parameters(args.seed)
    first, second = np.zeros(N_PARAMS), np.zeros(N_PARAMS)
    start = time.time()
    history: list[dict] = []
    episodes = 0
    with mp.get_context("forkserver").Pool(
        args.workers, initializer=_init_worker, initargs=(args.fidelity,)
    ) as pool:
        validate = Validator(pool)
        best_theta, best_fitness, best_generation = theta.copy(), np.inf, 0

        def checkpoint(generation: int) -> None:
            nonlocal best_theta, best_fitness, best_generation
            metrics = validate(theta)
            history.append({"generation": generation, "seconds": round(time.time() - start, 1), **metrics})
            mark = ""
            if metrics["fitness"] < best_fitness and not metrics["stranded"]:
                best_theta, best_fitness, best_generation = theta.copy(), metrics["fitness"], generation
                np.save(args.run_dir / "best_theta.npy", best_theta)
                mark = "  <- best"
            log(
                f"gen {generation:4d} t={time.time() - start:6.0f}s  val fitness {metrics['fitness']:.4f}  "
                f"cost x{metrics['cost_ratio']:.3f}  lead x{metrics['lead_ratio']:.3f}  "
                f"p95 x{metrics['p95_ratio']:.3f}  sla {metrics['sla_misses']:.1f}{mark}"
            )

        log(f"parameters: {N_PARAMS}; validation shifts: {len(validate.cases)}")
        checkpoint(0)  # the prior rule alone
        generation = 0
        while generation < args.generations and time.time() - start < args.max_minutes * 60:
            generation += 1
            cases = [
                (training_scenario(rng), TRAIN_SEED_BASE + int(rng.integers(1_000_000_000)))
                for _ in range(args.cases)
            ]
            references = pool.map(_reference, cases, chunksize=1)
            noise = rng.standard_normal((args.pairs, N_PARAMS))
            population = np.concatenate([theta + args.sigma * noise, theta - args.sigma * noise])
            results = pool.map(_evaluate, [(p, cases, references) for p in population], chunksize=1)
            episodes += len(population) * args.cases
            scores = np.array([np.mean([m["fitness"] for m in r]) for r in results])
            ranks = np.empty(len(scores))
            ranks[np.argsort(scores)] = np.linspace(-0.5, 0.5, len(scores))
            gradient = (ranks[: args.pairs] - ranks[args.pairs :]) @ noise / (args.pairs * args.sigma)
            gradient += 0.002 * theta  # weight decay
            first = 0.9 * first + 0.1 * gradient
            second = 0.99 * second + 0.01 * gradient**2
            decay = max(0.25, 1.0 - (time.time() - start) / (args.max_minutes * 60))
            step = args.lr * decay * (first / (1 - 0.9**generation))
            theta = theta - step / (np.sqrt(second / (1 - 0.99**generation)) + 1e-8)
            if generation % args.eval_every == 0:
                log(
                    f"gen {generation:4d} train fitness: median {np.median(scores):.4f} best {scores.min():.4f}"
                )
                checkpoint(generation)
        if generation % args.eval_every:
            checkpoint(generation)

    seconds = time.time() - start
    np.save(args.run_dir / "last_theta.npy", theta)
    (args.run_dir / "history.json").write_text(json.dumps(history, indent=2))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_onnx(best_theta, args.out_dir / MODEL_FILE)
    verify_onnx(best_theta, args.out_dir / MODEL_FILE)
    metadata = {
        "version": MODEL_VERSION,
        "feature_version": ft.FEATURE_VERSION,
        "k": ft.K,
        "candidate_features": ft.F,
        "global_features": ft.G,
        "obs_dim": ft.OBS_DIM,
        "actions": "0..k-1: candidate order, k: charge, k+1: wait",
        "normalisation": "fixed scaling inside openfleet.dispatch.features (no running statistics)",
        "algorithm": "evolution strategy on a residual (prior rule + MLP) candidate scorer",
        "fidelity": args.fidelity,
        "parameters": N_PARAMS,
        "seed": args.seed,
        "generations": generation,
        "best_generation": best_generation,
        "training_episodes": episodes,
        "training_episode_hours": TRAIN_EPISODE_SECONDS / 3600.0,
        "training_seconds": round(seconds, 1),
        "training_seed_base": TRAIN_SEED_BASE,
        "validation_seed_base": VALIDATION_SEED_BASE,
        "validation_scenarios": list(VALIDATION_SCENARIOS),
        "validation_history": history,
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%d"),
    }
    (args.out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    log(
        f"done in {seconds / 60:.1f} min, {episodes} episodes; best generation {best_generation} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
