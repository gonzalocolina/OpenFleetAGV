"""Render result tables from the benchmark JSON files.

    uv run python scripts/render_readme.py

Tables sit between `<!-- NAME:start -->` and `<!-- NAME:end -->` markers:

In `docs/benchmarks.md`:
* `fullsim`: dispatchers on paired seeds (results/fullsim_benchmark.json, traffic "timed")
* `traffic`: traffic-control variants, baseline dispatcher (same file)
* `stress`: higher load (results/fullsim_load.json) and a lossy network (results/fullsim_network.json)

In `src/openfleet/vision/README.md`:
* `vision_detection`: detection AP@0.5 and keypoint error (results/vision_eval.json)
* `vision_pose`: load pose errors on the realistic test set (results/vision_eval.json)
* `vision_actors`: person/forklift/robot recall and floor position error (results/vision_eval.json)
* `vision_speed`: inference and render timings (results/vision_eval.json)
* `vision_real`: zero-shot LOCO evaluation (results/vision_real_eval.json)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"baseline": "FIFO + nearest (baseline)", "ai": "AI dispatcher"}
TRAFFIC = {"timed": "time-aware routing + atomic sections", "legacy": "shortest path, no atomic sections"}


def ci(m: dict, fmt: str = "{:.0f}") -> str:
    return f"{fmt.format(m['mean'])} ({fmt.format(m['lo'])}–{fmt.format(m['hi'])})"


def diff(m: dict, fmt: str = "{:+.0f}") -> str:
    sig = " *" if (m["lo"] > 0 or m["hi"] < 0) else ""
    return f"{fmt.format(m['mean'])} [{fmt.format(m['lo'])}, {fmt.format(m['hi'])}]{sig}"


def config_rows(d: dict, key: str, labels: dict, keep=lambda c: True) -> list[str]:
    rows = []
    hours = d["duration_s"] / 3600
    for c in d["summary"]["configs"]:
        if not keep(c):
            continue
        m = c["metrics"]
        dock = c["docking"]
        rows.append(
            f"| {labels[c[key]]} | {c['rate']:g} | {ci(m['deliveriesPerHour'], '{:.1f}')} | {ci(m['meanLeadTime'])} s "
            f"| {ci(m['p95LeadTimeInclOpen'])} s | {ci(m['inboundBacklog'], '{:.1f}')} "
            f"| {m['stuckSeconds']['mean'] / 60 / hours:.0f} min | {c['runsWithStallOver5min']}/{c['n']} "
            f"| {c['human_contacts']} / {c['collisions_moving'] - c['human_contacts']} "
            f"| {c['min_human_clearance_m'] * 100:.0f} cm "
            f"| {dock['success'] / max(dock['attempts'], 1):.0%} |"
        )
    return rows


HEAD = (
    "| {first} | Load | Deliveries / h | Lead time, completed | p95 lead time incl. open orders "
    "| Pallets waiting at the gate (end) | Robot time stuck / h | Runs with a stall > 5 min "
    "| Contacts with people / other collisions | Closest pass to a person | Pick-ups succeeded |\n"
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
)


def fullsim_table(d: dict) -> str:
    rows = config_rows(d, "mode", LABEL, keep=lambda c: c["traffic"] == "timed")
    paired = [
        p
        for p in d["summary"]["paired"]
        if p["a"]["mode"] == "baseline" and p["b"]["mode"] == "ai" and p["a"]["traffic"] == p["b"]["traffic"]
    ]
    out = [HEAD.format(first="Dispatcher"), *rows]
    vision = "camera + lidar docking" if d["vision"] else "lidar-only docking"
    out.append(
        f"\nMean (95 % t-interval) over {len(d['seeds'])} seeds × {d['duration_s'] / 3600:.0f} h per dispatcher, "
        f"6 robots, 8 people, 2 manual forklifts, {vision}, trucks arriving on their own clock "
        "(open-loop demand; load 1.0 = 30 inbound pallets / h, line and kitting cycles scaled alike). "
        '"Incl. open orders" counts orders still open at the end as censored observations (Kaplan–Meier). '
        "[`scripts/bench_fullsim.py`](../scripts/bench_fullsim.py) to "
        "[`results/fullsim_benchmark.json`](../results/fullsim_benchmark.json)"
    )
    if paired:
        out.append(
            "\nPaired difference AI − baseline on the same seeds (mean [95 % bootstrap interval]; * = excludes 0):\n"
        )
        out.append(
            "| Load | Deliveries / h | Lead time, completed | p95 lead time incl. open | Pallets waiting (end) | Robot time stuck |"
        )
        out.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in paired:
            m = p["diff"]
            out.append(
                f"| {p['a']['rate']:g} | {diff(m['deliveriesPerHour'], '{:+.1f}')} | {diff(m['meanLeadTime'])} s "
                f"| {diff(m['p95LeadTimeInclOpen'])} s | {diff(m['inboundBacklog'], '{:+.1f}')} "
                f"| {diff(m['stuckSeconds'])} s |"
            )
    return "\n".join(out)


def traffic_table(d: dict) -> str:
    rows = config_rows(d, "traffic", TRAFFIC, keep=lambda c: c["mode"] == "baseline")
    out = [HEAD.format(first="Traffic control"), *rows]
    paired = [
        p
        for p in d["summary"]["paired"]
        if p["a"]["traffic"] != p["b"]["traffic"] and p["a"]["mode"] == p["b"]["mode"] == "baseline"
    ]
    out.append(
        f"\nBaseline dispatcher, the same {len(d['seeds'])} seeds × {d['duration_s'] / 3600:.0f} h as above; "
        "only the traffic control differs (both include every fix in "
        "[decisions §14-19](decisions.md))."
    )
    for p in paired:
        a, b = p["a"]["traffic"], p["b"]["traffic"]
        m = p["diff"]
        out.append(
            f"\nPaired difference {b} − {a}: deliveries/h {diff(m['deliveriesPerHour'], '{:+.1f}')}, "
            f"lead time {diff(m['meanLeadTime'])} s, p95 incl. open {diff(m['p95LeadTimeInclOpen'])} s, "
            f"robot time stuck {diff(m['stuckSeconds'])} s, longest stall {diff(m['longestStuck'])} s."
        )
    return "\n".join(out)


def stress_table(load: dict | None, net: dict | None) -> str:
    out = [HEAD.format(first="Condition")]
    if load:
        out += config_rows(load, "mode", {k: f"Higher load: {v}" for k, v in LABEL.items()})
    if net:
        n = net["network"]
        label = f"Lossy network ({n['latency'] * 1000:.0f} ms + up to {n['jitter'] * 1000:.0f} ms, {n['loss']:.0%} lost): "
        out += config_rows(net, "mode", {k: label + v for k, v in LABEL.items()})
        lost = sum(r["network"]["lost"] for r in net["runs"])
        resent = sum(r["network"]["orderResends"] for r in net["runs"])
        out.append(
            f"\nOver the lossy network {lost} VDA 5050 messages were dropped in {len(net['runs'])} runs and the fleet "
            f"manager re-sent {resent} orders / order updates that robots had not acknowledged. "
            "[`results/fullsim_load.json`](../results/fullsim_load.json), "
            "[`results/fullsim_network.json`](../results/fullsim_network.json)"
        )
    return "\n".join(out)


def vision_detection_block(d: dict) -> str:
    classes = ("pallet", "cart", "person", "forklift", "robot")
    r, c = d["test_realistic"], d["test_clutter"]
    conf = r["operating_point"]["conf"]
    rows = [
        "| Test set | pallet | cart | person | forklift | robot | **mAP** |",
        "|---|---|---|---|---|---|---|",
        f"| realistic ({r['images']}) | "
        + " | ".join(f"{r['AP50'][k]:.2f}" for k in classes)
        + f" | **{r['mAP50']:.2f}** |",
        f"| clutter ({c['images']}) | "
        + " | ".join(f"{c['AP50'][k]:.2f}" for k in classes)
        + f" | **{c['mAP50']:.2f}** |",
        f"| realistic: recall at conf {conf:g} | "
        + " | ".join(f"{r['operating_point']['recall'][k]:.2f}" for k in classes)
        + " | |",
    ]
    rk, ck = r["keypoint_error_px"], c["keypoint_error_px"]
    rows.append(
        "\nKeypoint error on matched, visible keypoints (median / p95 px): "
        f"pallet {rk['pallet']['median']:.2f} / {rk['pallet']['p95']:.2f} (realistic), "
        f"{ck['pallet']['median']:.2f} / {ck['pallet']['p95']:.2f} (clutter); "
        f"cart {rk['cart']['median']:.2f} / {rk['cart']['p95']:.2f} (realistic), "
        f"{ck['cart']['median']:.2f} / {ck['cart']['p95']:.2f} (clutter)."
    )
    return "\n".join(rows)


def vision_pose_block(d: dict) -> str:
    lp = d["test_realistic"]["load_pose"]
    rows = [
        "| Load, distance (n) | Method | lateral cm | longitudinal cm | yaw deg | entry face cm |",
        "|---|---|---|---|---|---|",
    ]

    def fmt_pair(m: dict) -> str:
        return f"{m['median']:.1f} / {m['p95']:.1f}"

    for cls in ("pallet", "cart"):
        for dist, label in (("1-2m", "1–2 m"), ("2-3m", "2–3 m"), ("3-5m", "3–5 m")):
            b = lp[cls][dist]
            kp, nb = b["keypoints_pnp"], b["naive_baseline"]
            rows.append(
                f"| {cls} {label} ({b['detected']}/{b['n']}) | keypoints + fit "
                f"| {fmt_pair(kp['lateral_cm'])} | {fmt_pair(kp['longitudinal_cm'])} "
                f"| {fmt_pair(kp['yaw_deg'])} | {fmt_pair(kp['face_lateral_cm'])} |"
            )
            rows.append(
                f"| | naive box baseline "
                f"| {fmt_pair(nb['lateral_cm'])} | {fmt_pair(nb['longitudinal_cm'])} "
                f"| {fmt_pair(nb['yaw_deg'])} | {fmt_pair(nb['face_lateral_cm'])} |"
            )
    return "\n".join(rows)


def vision_actors_block(d: dict) -> str:
    rec = d["test_realistic"]["recall_by_distance"]
    err = d["test_realistic"]["ground_position_error_m"]
    bins = ("0-3m", "3-5m", "5-8m")
    rows = [
        "| | 0–3 m | 3–5 m | 5–8 m |",
        "|---|---|---|---|",
    ]
    for cls in ("person", "forklift", "robot"):
        rows.append(f"| {cls} recall | " + " | ".join(f"{rec[cls][b]['recall']:.2f}" for b in bins) + " |")
    for cls in ("person", "forklift"):
        rows.append(
            f"| {cls} floor position error, median / p95 m | "
            + " | ".join(f"{err[cls][b]['median']:.2f} / {err[cls][b]['p95']:.2f}" for b in bins)
            + " |"
        )
    return "\n".join(rows)


def vision_speed_block(d: dict) -> str:
    lat = d["latency"]
    ren = d["renderer"]["ms_per_frame_with_ground_truth"]
    return "\n".join(
        [
            "| Step | median | p95 |",
            "|---|---|---|",
            f"| `detect`, 1 thread | {lat['1_threads']['detect_ms']['median']:.2f} ms | {lat['1_threads']['detect_ms']['p95']:.2f} ms |",
            f"| `detect`, 4 threads | {lat['4_threads']['detect_ms']['median']:.2f} ms | {lat['4_threads']['detect_ms']['p95']:.2f} ms |",
            f"| load pose fit, per load | {lat['load_pose_ms']['median']:.2f} ms | {lat['load_pose_ms']['p95']:.2f} ms |",
            f"| render a training frame with ground truth | {ren['median']:.2f} ms | {ren['p95']:.2f} ms |",
        ]
    )


def vision_real_block(d: dict) -> str:
    conf = d["protocol"]["operating_conf"]
    slices = [
        ("Full LOCO (`all`, min side ≥ 4 px)", d["direct_resize"]["all"]),
        ("Near floor-level (`near_floor`)", d["direct_resize"]["near_floor"]),
        ("Near floor-level, center-cropped 4:3", d["center_crop_4_3"]["near_floor"]),
    ]
    n_img = d["direct_resize"]["all"]["images"]
    rows = [
        f"| Evaluation slice ({n_img:,} images) | pallet AP@0.5 | forklift AP@0.5 | shared mAP@0.5 | pallet P / R @ {conf:g} | forklift P / R @ {conf:g} |",
        "|---|---|---|---|---|---|",
    ]
    for label, s in slices:
        op = s["operating_point"]
        rows.append(
            f"| {label} | {s['AP50']['pallet']:.3f} | {s['AP50']['forklift']:.3f} | **{s['mAP50_shared']:.3f}** "
            f"| {op['precision']['pallet']:.2f} / {op['recall']['pallet']:.3f} "
            f"| {op['precision']['forklift']:.2f} / {op['recall']['forklift']:.3f} |"
        )
    return "\n".join(rows)


def put(text: str, name: str, body: str) -> str:
    block = f"<!-- {name}:start -->\n{body}\n<!-- {name}:end -->"
    pat = rf"<!-- {name}:start -->.*?<!-- {name}:end -->"
    if re.search(pat, text, flags=re.S):
        return re.sub(pat, lambda _: block, text, flags=re.S)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit non-zero if any rendered table is out of date")
    args = ap.parse_args()

    stale: list[Path] = []

    def sync(path: Path, new_text: str) -> None:
        if new_text != path.read_text():
            if args.check:
                stale.append(path)
            else:
                path.write_text(new_text)

    readme = ROOT / "docs" / "benchmarks.md"
    text = readme.read_text()
    full = json.loads((ROOT / "results" / "fullsim_benchmark.json").read_text())
    body = fullsim_table(full)
    text = put(text, "fullsim", body)
    if not args.check:
        print(body)
    if any(c["traffic"] == "legacy" for c in full["summary"]["configs"]):
        body = traffic_table(full)
        text = put(text, "traffic", body)
        if not args.check:
            print(body)
    files = [ROOT / "results" / f for f in ("fullsim_load.json", "fullsim_network.json")]
    load, net = (json.loads(f.read_text()) if f.exists() else None for f in files)
    if load or net:
        body = stress_table(load, net)
        text = put(text, "stress", body)
        if not args.check:
            print(body)
    sync(readme, text)

    vision_readme = ROOT / "src" / "openfleet" / "vision" / "README.md"
    if vision_readme.exists():
        vtext = vision_readme.read_text()
        ve_path = ROOT / "results" / "vision_eval.json"
        if ve_path.exists():
            ve = json.loads(ve_path.read_text())
            vtext = put(vtext, "vision_detection", vision_detection_block(ve))
            vtext = put(vtext, "vision_pose", vision_pose_block(ve))
            vtext = put(vtext, "vision_actors", vision_actors_block(ve))
            vtext = put(vtext, "vision_speed", vision_speed_block(ve))
        vr_path = ROOT / "results" / "vision_real_eval.json"
        if vr_path.exists():
            vr = json.loads(vr_path.read_text())
            vtext = put(vtext, "vision_real", vision_real_block(vr))
        sync(vision_readme, vtext)

    if stale:
        rel = ", ".join(str(p.relative_to(ROOT)) for p in stale)
        print(
            f"Benchmark tables out of date ({rel}); run `uv run python scripts/render_readme.py`.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
