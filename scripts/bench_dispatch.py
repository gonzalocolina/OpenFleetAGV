"""Benchmark all dispatchers on held-out 8 h shifts.

Every dispatcher runs the same (scenario, seed) workloads, so differences are paired.
Test seeds (900000+) are used neither for training nor for model selection.

Usage:  uv run python scripts/bench_dispatch.py [--seeds 30] [--workers 6]
Writes results/dispatch_benchmark.json and docs/img/dispatch_benchmark.png.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import multiprocessing as mp

import numpy as np
from scipy import stats

from openfleet.dispatch import make_dispatcher
from openfleet.dispatch.ai import METADATA_FILE, AIDispatcher, resolve_model_dir
from openfleet.dispatch.fastsim import FastSim, Scenario, standard_scenarios
from openfleet.dispatch.policy import PriorPolicy

ROOT = Path(__file__).resolve().parents[1]
TEST_SEED_BASE = 900_000
DISPATCHERS = ("ai", "baseline", "nearest", "hungarian", "hungarian_oppcharge", "prior_rule")
LABELS = {
    "ai": "AI (learned)",
    "baseline": "FIFO + nearest robot (baseline)",
    "nearest": "Nearest task",
    "hungarian": "Hungarian",
    "hungarian_oppcharge": "Hungarian + opportunity charging",
    "prior_rule": "Prior rule only (ablation)",
}
# Fixed categorical order of a colour-vision-safe palette; colour follows the dispatcher.
COLORS = {
    "ai": "#257de0",
    "baseline": "#f47230",
    "nearest": "#00b894",
    "hungarian": "#f2a600",
    "hungarian_oppcharge": "#ee7fac",
    "prior_rule": "#008a17",
}
METRICS = (
    "throughput_per_h",
    "mean_lead_s",
    "p95_lead_s",
    "urgent_mean_lead_s",
    "mean_wait_s",
    "empty_travel_ratio",
    "utilisation",
    "stranded",
    "sla_misses",
    "sla_miss_rate",
    "charge_sessions",
    "min_final_soc",
    "mean_final_soc",
)
# Present at every fidelity. `abstract` leaves them at zero; `floor` is the point of them.
EXTRA_METRICS = ("stall_s", "dock_retries")


def build(name: str):
    if name == "prior_rule":
        return AIDispatcher(infer=PriorPolicy())
    return make_dispatcher(name)


class _Timed:
    def __init__(self, inner):
        self.inner = inner
        self.seconds, self.calls = 0.0, 0

    def decide(self, state):
        start = time.perf_counter()
        decisions = self.inner.decide(state)
        self.seconds += time.perf_counter() - start
        self.calls += 1
        return decisions


_CACHE: dict = {}


_FIDELITY = "abstract"


def _init_worker(fidelity: str) -> None:
    global _FIDELITY
    _FIDELITY = fidelity


def run_case(job: tuple[str, Scenario, int]) -> dict:
    name, scenario, seed = job
    if name not in _CACHE:
        _CACHE[name] = build(name)
    timed = _Timed(_CACHE[name])
    metrics = FastSim(scenario, seed, fidelity=_FIDELITY).run(timed)
    metrics["decide_ms"] = 1000.0 * timed.seconds / max(timed.calls, 1)
    return metrics


def mean_ci(values: np.ndarray) -> dict[str, float]:
    """Mean and half-width of the Student-t 95 % confidence interval."""
    n = len(values)
    half = float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": float(values.mean()), "ci95": half}


def paired(values: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    result = mean_ci(values - reference)
    base = float(reference.mean())
    result["pct"] = 100.0 * result["mean"] / base if base else 0.0
    result["pct_ci95"] = 100.0 * result["ci95"] / base if base else 0.0
    return result


def plot(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = list(report["scenarios"])
    others = [d for d in DISPATCHERS if d != "baseline"]
    panels = (
        ("mean_lead_s", "Mean lead time"),
        ("p95_lead_s", "p95 lead time"),
        ("sla_misses", "SLA misses"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 7.6), sharey=True)
    offsets = np.linspace(-0.3, 0.3, len(others))
    for ax, (metric, title) in zip(axes, panels, strict=True):
        for j, name in enumerate(others):
            ys, xs, errors = [], [], []
            for i, scenario in enumerate(scenarios):
                entry = report["scenarios"][scenario]
                if entry["results"]["baseline"][metric]["mean"] < 2.0 and metric == "sla_misses":
                    continue  # a relative change of almost no misses is meaningless
                diff = entry["vs_baseline"][name][metric]
                ys.append(i + offsets[j])
                xs.append(diff["pct"])
                errors.append(diff["pct_ci95"])
            ax.errorbar(
                xs,
                ys,
                xerr=errors,
                fmt="o",
                ms=8 if name == "ai" else 5.5,
                color=COLORS[name],
                mec="white",
                mew=1.2,
                elinewidth=1.5,
                label=LABELS[name],
                zorder=4 if name == "ai" else 3,
            )
        ax.axvline(0, color=COLORS["baseline"], lw=2)
        if metric == "sla_misses":
            ax.set_xlim(-105, 10)  # a change below -100 % is impossible; only CI whiskers reach there
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
        ax.set_xlabel("change vs FIFO baseline (%), lower is better", fontsize=9, color="#666666")
        ax.grid(axis="x", color="#e8e8e8", lw=0.8)
        for i in range(1, len(scenarios)):
            ax.axhline(i - 0.5, color="#e8e8e8", lw=0.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors="#666666", labelsize=9, left=False)
    axes[0].set_yticks(range(len(scenarios)), scenarios)
    axes[0].set_ylim(len(scenarios) - 0.5, -0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=COLORS["baseline"], lw=2))
    labels.append(LABELS["baseline"])
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(
        f"Dispatchers on {report['seeds']} held-out 8 h shifts per scenario (paired means, 95 % CI)",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fidelity", default="abstract", choices=["abstract", "floor"])
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "dispatch_benchmark.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "docs" / "img" / "dispatch_benchmark.png")
    args = parser.parse_args()

    scenarios = standard_scenarios()
    seeds = [TEST_SEED_BASE + i for i in range(args.seeds)]
    jobs = [(d, s, seed) for s in scenarios.values() for d in DISPATCHERS for seed in seeds]
    start = time.time()
    with mp.get_context("forkserver").Pool(
        args.workers, initializer=_init_worker, initargs=(args.fidelity,)
    ) as pool:
        outputs = pool.map(run_case, jobs, chunksize=2)
    raw: dict = {}
    for (name, scenario, _), metrics in zip(jobs, outputs, strict=True):
        raw.setdefault(scenario.name, {}).setdefault(name, []).append(metrics)

    report: dict = {
        "seeds": args.seeds,
        "fidelity": args.fidelity,
        "test_seed_base": TEST_SEED_BASE,
        "shift_hours": 8,
        "dispatchers": {d: LABELS[d] for d in DISPATCHERS},
        "model": {
            k: v
            for k, v in json.loads((resolve_model_dir() / METADATA_FILE).read_text()).items()
            if k != "validation_history"
        },
        "scenarios": {},
    }
    arrays = {
        s: {
            d: {
                m: np.array([r[m] for r in raw[s][d]])
                for m in (*METRICS, *EXTRA_METRICS, "created", "decide_ms")
            }
            for d in DISPATCHERS
        }
        for s in raw
    }
    for name, scenario in scenarios.items():
        data = arrays[name]
        report["scenarios"][name] = {
            "fleet": {"pallet": scenario.n_pallet, "cart": scenario.n_cart},
            "demand": {"pallet": scenario.pallet_demand, "cart": scenario.cart_demand},
            "soc_range": list(scenario.soc_range),
            "orders_per_shift": float(data["baseline"]["created"].mean()),
            "results": {d: {m: mean_ci(data[d][m]) for m in (*METRICS, *EXTRA_METRICS)} for d in DISPATCHERS},
            "vs_baseline": {
                d: {m: paired(data[d][m], data["baseline"][m]) for m in METRICS} for d in DISPATCHERS
            },
            "ai_vs": {
                d: {m: paired(data["ai"][m], data[d][m]) for m in METRICS} for d in DISPATCHERS if d != "ai"
            },
        }

    # Pooled summary: per (scenario, seed) ratio to the baseline, averaged over scenarios.
    overall: dict = {}
    for d in DISPATCHERS:
        overall[d] = {}
        for metric in ("mean_lead_s", "p95_lead_s", "mean_wait_s", "urgent_mean_lead_s"):
            per_seed = np.mean([arrays[s][d][metric] / arrays[s]["baseline"][metric] for s in arrays], axis=0)
            overall[d][f"{metric}_ratio"] = mean_ci(per_seed)
        for metric in ("sla_misses", "throughput_per_h", "empty_travel_ratio", "utilisation"):
            overall[d][metric] = mean_ci(np.mean([arrays[s][d][metric] for s in arrays], axis=0))
        overall[d]["stranded_total"] = float(sum(arrays[s][d]["stranded"].sum() for s in arrays))
        overall[d]["decide_ms"] = float(np.mean([arrays[s][d]["decide_ms"].mean() for s in arrays]))
    report["overall"] = overall
    # Paired per-seed difference AI - other, averaged over scenarios, in percentage points of
    # the baseline lead time (SLA misses: orders per shift).
    report["overall_ai_vs"] = {}
    for d in DISPATCHERS:
        if d == "ai":
            continue
        entry = {}
        for metric in ("mean_lead_s", "p95_lead_s"):
            diff = np.mean(
                [
                    (arrays[s]["ai"][metric] - arrays[s][d][metric]) / arrays[s]["baseline"][metric]
                    for s in arrays
                ],
                axis=0,
            )
            entry[f"{metric}_points"] = mean_ci(100.0 * diff)
        for metric in ("sla_misses", "throughput_per_h"):
            entry[metric] = mean_ci(
                np.mean([arrays[s]["ai"][metric] - arrays[s][d][metric] for s in arrays], axis=0)
            )
        report["overall_ai_vs"][d] = entry
    report["wall_seconds"] = round(time.time() - start, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    plot(report, args.figure)

    columns = (
        "throughput_per_h",
        "mean_lead_s",
        "p95_lead_s",
        "mean_wait_s",
        "empty_travel_ratio",
        "utilisation",
    )
    for name, entry in report["scenarios"].items():
        print(f"\n== {name} ({entry['orders_per_shift']:.0f} orders/shift)")
        print(
            f"{'dispatcher':22s}"
            + "".join(f"{c[:14]:>17s}" for c in columns)
            + f"{'sla_misses':>14s}{'stranded':>9s}"
        )
        for d in DISPATCHERS:
            r = entry["results"][d]
            cells = "".join(f"{r[c]['mean']:>10.2f}±{r[c]['ci95']:<6.2f}" for c in columns)
            print(
                f"{d:22s}{cells}{r['sla_misses']['mean']:>8.1f}±{r['sla_misses']['ci95']:<5.1f}{r['stranded']['mean']:>8.2f}"
            )
    print("\n== overall (ratios are relative to the baseline)")
    for d in DISPATCHERS:
        o = overall[d]
        print(
            f"{d:22s} lead x{o['mean_lead_s_ratio']['mean']:.3f}±{o['mean_lead_s_ratio']['ci95']:.3f} "
            f"p95 x{o['p95_lead_s_ratio']['mean']:.3f}±{o['p95_lead_s_ratio']['ci95']:.3f} "
            f"sla {o['sla_misses']['mean']:.1f}±{o['sla_misses']['ci95']:.1f} "
            f"thr {o['throughput_per_h']['mean']:.2f} stranded {o['stranded_total']:.0f} "
            f"decide {o['decide_ms']:.2f} ms"
        )
    print(f"\nwrote {args.out} and {args.figure} in {report['wall_seconds']} s")


if __name__ == "__main__":
    main()
