"""
Smart Courier Dispatch & Route Planner — CLI Entry Point
Course: Design & Analysis of Algorithms (ETCCDA302)
Student: Tarun Sharma | Roll No: 2501010034 | K.R. Mangalam University

Commands:
    python main.py run --dataset datasets/small_dataset.json
    python main.py benchmark
    python main.py build-all
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from core import benchmarker, reporter, visualizer
from core.dispatcher import build_dispatch_plan
from core.io_manager import load_scenario_json

DATA_DIR = os.path.join(HERE, "datasets")
ART_DIR = os.path.join(HERE, "artifacts")


def cmd_run(dataset_path: str, sort_algo: str = "merge", draw_map: bool = True) -> str:
    scenario = load_scenario_json(dataset_path)
    plan = build_dispatch_plan(scenario, sort_algo=sort_algo, capture_dp_trace=True, exact_tsp_cap=10)
    full_text = "\n".join(
        [
            reporter.report_phase1(scenario),
            reporter.report_phase2(plan),
            reporter.report_phase3(plan),
            reporter.report_summary(plan),
        ]
    )
    print(full_text)
    if draw_map and visualizer.HAS_MATPLOTLIB and scenario.network.coordinates and len(scenario.network.node_ids) <= 60:
        map_path = os.path.join(ART_DIR, "charts", f"route_map_{scenario.scenario_name}.png")
        visualizer.plot_dispatch_map(map_path, plan)
        print(f"\nRoute map exported to: {os.path.relpath(map_path, HERE)}")
    return full_text


def cmd_benchmark() -> str:
    res = benchmarker.execute_all_benchmarks(DATA_DIR, os.path.join(ART_DIR, "benchmarks"))
    txt = benchmarker.format_benchmark_report(res)
    print("\n" + txt)
    charts = visualizer.generate_all_charts(res, os.path.join(ART_DIR, "charts"))
    for c in charts:
        print("Chart exported:", os.path.relpath(c, HERE))
    return txt


def cmd_build_all() -> None:
    os.makedirs(os.path.join(ART_DIR, "traces"), exist_ok=True)
    os.makedirs(os.path.join(ART_DIR, "terminal_renders"), exist_ok=True)

    # Small dataset with full phase breakdown + PNG renders
    small_sc = load_scenario_json(os.path.join(DATA_DIR, "small_dataset.json"))
    small_plan = build_dispatch_plan(small_sc, capture_dp_trace=True, exact_tsp_cap=10)
    p1 = reporter.report_phase1(small_sc)
    p2 = reporter.report_phase2(small_plan)
    p3 = reporter.report_phase3(small_plan, max_trips_detail=3)
    sm = reporter.report_summary(small_plan)
    small_full = "\n".join([p1, p2, p3, sm])

    with open(os.path.join(ART_DIR, "traces", "trace_small_dataset.txt"), "w", encoding="utf-8") as f:
        f.write(small_full)

    if visualizer.HAS_MATPLOTLIB:
        visualizer.plot_dispatch_map(os.path.join(ART_DIR, "charts", "route_map_gurugram_small.png"), small_plan)
        visualizer.render_console_png(p1, os.path.join(ART_DIR, "terminal_renders", "01_phase1_design.png"), "Phase 1 — Problem Design")
        visualizer.render_console_png(p2, os.path.join(ART_DIR, "terminal_renders", "02_phase2_packing.png"), "Phase 2 — Sorting & 0/1 Knapsack DP")
        visualizer.render_console_png(p3, os.path.join(ART_DIR, "terminal_renders", "03_phase3_routing.png"), "Phase 3 — Dijkstra & NN-TSP Routing")
        visualizer.render_console_png(sm, os.path.join(ART_DIR, "terminal_renders", "04_dispatch_summary.png"), "Phase 5 — Final Dispatch Summary")

    # Medium & Large datasets
    for name in ("medium", "large"):
        sc = load_scenario_json(os.path.join(DATA_DIR, f"{name}_dataset.json"))
        pl = build_dispatch_plan(sc, capture_dp_trace=False, exact_tsp_cap=8)
        txt = "\n".join(
            [
                reporter.report_phase1(sc),
                reporter.report_phase2(pl, max_rows=10),
                reporter.report_phase3(pl, max_trips_detail=2),
                reporter.report_summary(pl),
            ]
        )
        with open(os.path.join(ART_DIR, "traces", f"trace_{name}_dataset.txt"), "w", encoding="utf-8") as f:
            f.write(txt)
        if visualizer.HAS_MATPLOTLIB and name == "medium":
            visualizer.plot_dispatch_map(os.path.join(ART_DIR, "charts", "route_map_ncr_medium.png"), pl)

    bench_txt = cmd_benchmark()
    with open(os.path.join(ART_DIR, "traces", "trace_benchmarks.txt"), "w", encoding="utf-8") as f:
        f.write(bench_txt)
    if visualizer.HAS_MATPLOTLIB:
        visualizer.render_console_png(bench_txt, os.path.join(ART_DIR, "terminal_renders", "05_phase4_benchmarks.png"), "Phase 4 — Performance Benchmarks")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Courier Dispatch & Route Planner")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run full dispatch pipeline on a JSON dataset")
    p_run.add_argument("--dataset", default=os.path.join(DATA_DIR, "small_dataset.json"))
    p_run.add_argument("--sort", default="merge", choices=["merge", "quick", "heap", "insertion", "timsort"])

    sub.add_parser("benchmark", help="Run Phase 4 multi-scale benchmarks and generate charts")
    sub.add_parser("build-all", help="Regenerate all traces, charts, and terminal renders")

    args = parser.parse_args()
    if args.command == "benchmark":
        cmd_benchmark()
    elif args.command == "build-all":
        cmd_build_all()
    else:
        ds_path = getattr(args, "dataset", os.path.join(DATA_DIR, "small_dataset.json"))
        s_algo = getattr(args, "sort", "merge")
        cmd_run(ds_path, sort_algo=s_algo)


if __name__ == "__main__":
    main()
