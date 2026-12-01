"""Render the full-system results table of the README from results/fullsim_benchmark.json.

    uv run python scripts/render_readme.py

The table sits between <!-- fullsim:start --> and <!-- fullsim:end --> in README.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def table(d: dict) -> str:
    runs = d["runs"]
    hours = d["duration_s"] / 3600
    rows = []
    for mode, label in (("baseline", "FIFO + nearest (baseline)"), ("ai", "AI dispatcher")):
        sel = [r for r in runs if r["mode"] == mode]
        done = [r["kpis"]["completed"] / hours for r in sel]
        lead = [r["kpis"]["meanLeadTime"] for r in sel if r["kpis"]["completed"]]
        p95 = [r["kpis"]["p95LeadTime"] for r in sel if r["kpis"]["completed"]]
        coll = sum(r["safety"]["collisions_moving"] for r in sel)
        hum = sum(r["safety"]["human_contacts"] for r in sel)
        clear = min(
            r["safety"]["min_human_clearance_m"]
            for r in sel
            if r["safety"]["min_human_clearance_m"] is not None
        )
        att = sum(r["docking"]["attempts"] for r in sel)
        ok = sum(r["docking"]["success"] for r in sel)
        loc = np.mean([r["localization"]["mean_m"] for r in sel]) * 100
        loc95 = np.mean([r["localization"]["p95_m"] for r in sel]) * 100
        rows.append(
            f"| {label} | {np.mean(done):.1f} ({min(done):.0f}–{max(done):.0f}) | {np.mean(lead):.0f} s | {np.mean(p95):.0f} s "
            f"| {coll} | {hum} | {clear * 100:.0f} cm | {ok}/{att} ({ok / att:.0%}) | {loc:.1f} / {loc95:.1f} cm |"
        )
    head = (
        "| Dispatcher | Deliveries / h (min–max over seeds) | Mean lead time | p95 lead time | Collisions while moving "
        "| Contacts with people | Closest pass to a person | Pick-ups succeeded | Localisation error mean / p95 |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    seeds = ", ".join(map(str, d["seeds"]))
    note = (
        f"\n\n{len(d['seeds'])} seeds ({seeds}) × {hours:.0f} h of simulated time per dispatcher, 6 robots, 8 people, 2 manual "
        "forklifts, camera + lidar docking. [`scripts/bench_fullsim.py`](scripts/bench_fullsim.py) → "
        "[`results/fullsim_benchmark.json`](results/fullsim_benchmark.json)"
    )
    return head + "\n" + "\n".join(rows) + note


def main() -> None:
    d = json.loads((ROOT / "results" / "fullsim_benchmark.json").read_text())
    readme = ROOT / "README.md"
    text = readme.read_text()
    block = f"<!-- fullsim:start -->\n{table(d)}\n<!-- fullsim:end -->"
    if "<!-- fullsim:start -->" in text:
        text = re.sub(r"<!-- fullsim:start -->.*?<!-- fullsim:end -->", lambda _: block, text, flags=re.S)
    else:
        text = text.replace("FULLSIM_TABLE", block)
    readme.write_text(text)
    print(table(d))


if __name__ == "__main__":
    main()
