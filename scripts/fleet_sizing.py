"""Digital-twin fleet sizing: how many pallet robots does a given transport demand need?

For each demand level (average pallet orders per hour over an 8 h shift with the usual
hourly peaks) and each fleet size, run several held-out shifts and report throughput and
p95 lead time. The recommendation is the smallest fleet that delivers at least 98 % of the
orders and keeps the p95 lead time below the target, averaged over the shifts.

Usage:  uv run python scripts/fleet_sizing.py [--demand 60 100] [--target-p95 600]
Writes results/dispatch_fleet_sizing.json and docs/img/dispatch_fleet_sizing.png.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import multiprocessing as mp

import numpy as np
from scipy import stats

from openfleet.dispatch import make_dispatcher
from openfleet.dispatch.fastsim import FLOWS, Scenario, run_shift

ROOT = Path(__file__).resolve().parents[1]
SIZING_SEED_BASE = 950_000
DISPATCHERS = ("ai", "baseline", "hungarian_oppcharge")
LABELS = {
    "ai": "AI (learned)",
    "baseline": "FIFO baseline",
    "hungarian_oppcharge": "Hungarian + opp. charging",
}
COLORS = {"ai": "#257de0", "baseline": "#f47230", "hungarian_oppcharge": "#ee7fac"}
PALLET_ORDERS_AT_SCALE_1 = sum(rate for src, dst, rate in FLOWS if "kit" not in (src, dst))

_CACHE: dict = {}


def run_case(job: tuple[str, Scenario, int]) -> dict:
    name, scenario, seed = job
    if name not in _CACHE:
        _CACHE[name] = make_dispatcher(name)
    return run_shift(_CACHE[name], scenario, seed)


def mean_ci(values: np.ndarray) -> dict[str, float]:
    n = len(values)
    half = float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": float(values.mean()), "ci95": half}


def plot(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    demands = list(report["demand_levels"])
    fig, axes = plt.subplots(2, len(demands), figsize=(5.6 * len(demands), 7.4), squeeze=False, sharex="col")
    target = report["target_p95_s"]
    for col, demand in enumerate(demands):
        level = report["demand_levels"][demand]
        top, bottom = axes[0][col], axes[1][col]
        for name in DISPATCHERS:
            fleets = [row["robots"] for row in level["fleets"]]
            for ax, metric, scale in ((top, "throughput_per_h", 1.0), (bottom, "p95_lead_s", 1 / 60.0)):
                mean = np.array([row["results"][name][metric]["mean"] for row in level["fleets"]]) * scale
                half = np.array([row["results"][name][metric]["ci95"] for row in level["fleets"]]) * scale
                ax.plot(fleets, mean, "-o", color=COLORS[name], lw=2, ms=6, mec="white", label=LABELS[name])
                ax.fill_between(fleets, mean - half, mean + half, color=COLORS[name], alpha=0.15, lw=0)
        top.set_ylim(0, level["offered_per_h"] * 1.15)
        top.axhline(level["offered_per_h"], color="#666666", lw=1, ls="--")
        top.annotate(
            "offered demand",
            (fleets[-1], level["offered_per_h"]),
            ha="right",
            va="bottom",
            fontsize=8,
            color="#666666",
        )
        bottom.axhline(target / 60.0, color="#666666", lw=1, ls="--")
        bottom.annotate(
            f"target {target / 60:.0f} min",
            (fleets[-1], target / 60.0),
            ha="right",
            va="bottom",
            fontsize=8,
            color="#666666",
        )
        bottom.set_yscale("log")
        bottom.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 40, 80, 160]))
        bottom.yaxis.set_minor_locator(NullLocator())
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        top.set_title(f"{demand} pallet orders/h", loc="left", fontsize=11)
        bottom.set_xlabel("pallet robots in the fleet", color="#666666", fontsize=9)
        bottom.set_xticks(fleets)
        for ax in (top, bottom):
            ax.grid(color="#e8e8e8", lw=0.8)
            ax.tick_params(colors="#666666", labelsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("delivered orders per hour", color="#666666", fontsize=9)
    axes[1][0].set_ylabel("p95 lead time (min, log scale)", color="#666666", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(
        f"Fleet sizing in the abstract twin: mean of {report['seeds']} 8 h shifts, 95 % CI",
        x=0.01,
        ha="left",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--demand", type=float, nargs="+", default=[60.0, 100.0], help="pallet orders per hour"
    )
    parser.add_argument("--min-robots", type=int, default=3)
    parser.add_argument("--max-robots", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--target-p95", type=float, default=600.0, help="seconds")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "dispatch_fleet_sizing.json")
    parser.add_argument("--figure", type=Path, default=ROOT / "docs" / "img" / "dispatch_fleet_sizing.png")
    args = parser.parse_args()

    seeds = [SIZING_SEED_BASE + i for i in range(args.seeds)]
    report: dict = {
        "seeds": args.seeds,
        "seed_base": SIZING_SEED_BASE,
        "target_p95_s": args.target_p95,
        "min_delivered_fraction": 0.98,
        "chargers": 3,
        "demand_levels": {},
    }
    with mp.get_context("forkserver").Pool(args.workers) as pool:
        for demand in args.demand:
            fleets, recommended = [], {}
            for robots in range(args.min_robots, args.max_robots + 1):
                scenario = Scenario(
                    name="sizing",
                    n_pallet=robots,
                    n_cart=0,
                    pallet_demand=demand / PALLET_ORDERS_AT_SCALE_1,
                    cart_demand=0.0,
                )
                results = {}
                for name in DISPATCHERS:
                    runs = pool.map(run_case, [(name, scenario, seed) for seed in seeds])
                    results[name] = {
                        metric: mean_ci(np.array([r[metric] for r in runs]))
                        for metric in (
                            "throughput_per_h",
                            "p95_lead_s",
                            "mean_lead_s",
                            "utilisation",
                            "stranded",
                            "sla_misses",
                        )
                    }
                    results[name]["delivered_fraction"] = mean_ci(
                        np.array([r["delivered"] / r["created"] for r in runs])
                    )
                    offered = float(np.mean([r["created"] for r in runs])) / 8.0
                    meets = (
                        results[name]["p95_lead_s"]["mean"] <= args.target_p95
                        and results[name]["delivered_fraction"]["mean"] >= 0.98
                    )
                    if meets:
                        recommended.setdefault(name, robots)
                fleets.append({"robots": robots, "results": results})
            report["demand_levels"][f"{demand:g}"] = {
                "offered_per_h": offered,
                "recommended_robots": {name: recommended.get(name) for name in DISPATCHERS},
                "fleets": fleets,
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    plot(report, args.figure)
    for demand, level in report["demand_levels"].items():
        print(f"\n== {demand} pallet orders/h (offered {level['offered_per_h']:.1f}/h)")
        for row in level["fleets"]:
            cells = "  ".join(
                f"{name}: {row['results'][name]['throughput_per_h']['mean']:.1f}/h p95 "
                f"{row['results'][name]['p95_lead_s']['mean'] / 60:.1f} min"
                for name in DISPATCHERS
            )
            print(f"{row['robots']:>2d} robots  {cells}")
        print(f"recommended fleet: {level['recommended_robots']}")


if __name__ == "__main__":
    main()
