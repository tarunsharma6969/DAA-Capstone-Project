"""
Visualization & Terminal Render Generator (Charts, Route Maps & PNG Evidence)
"""

import os
from typing import Dict, List, Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except Exception:
    HAS_MATPLOTLIB = False

from .dispatcher import PIPELINE_STAGES
from .domain import DispatchPlan

PALETTE = ["#1d4ed8", "#b91c1c", "#15803d", "#b45309", "#6d28d9", "#0e7490"]


def _export_fig(fig, filepath: str) -> str:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.tight_layout()
    fig.savefig(filepath, dpi=140)
    plt.close(fig)
    return filepath


def plot_scaling_lines(
    filepath: str,
    title: str,
    x_label: str,
    x_vals: List[int],
    series: Dict[str, List[Optional[float]]],
    log_y: bool = False,
) -> str:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for idx, (label, y_sec) in enumerate(series.items()):
        xs = [x for x, y in zip(x_vals, y_sec) if y is not None]
        ys = [y * 1000.0 for y in y_sec if y is not None]
        ax.plot(xs, ys, marker="o", linewidth=2.0, color=PALETTE[idx % len(PALETTE)], label=label)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Runtime (ms)")
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    return _export_fig(fig, filepath)


def plot_tsp_optimality(filepath: str, k_vals: List[int], ratios: Dict[str, List[float]]) -> str:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for idx, (label, r_vals) in enumerate(ratios.items()):
        ax.plot(k_vals, r_vals, marker="s", linewidth=2.0, color=PALETTE[idx], label=label)
    ax.axhline(1.0, color="#475569", linestyle="--", label="Exact Held-Karp Optimum (1.00x)")
    ax.set_title("TSP Approximation Quality (Tour Distance / Exact Optimum)", fontweight="bold")
    ax.set_xlabel("Delivery Stops per Trip (K)")
    ax.set_ylabel("Approximation Ratio")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    return _export_fig(fig, filepath)


def plot_pipeline_bars(filepath: str, pipeline: Dict[str, dict]) -> str:
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    labels = list(pipeline.keys())
    bar_w = 0.19
    for idx, stage in enumerate(PIPELINE_STAGES):
        vals = [max(pipeline[lbl]["timings"][stage] * 1000.0, 1e-3) for lbl in labels]
        ax.bar([x + idx * bar_w for x in range(len(labels))], vals, width=bar_w, color=PALETTE[idx], label=stage.upper())
    ax.set_xticks([x + 1.5 * bar_w for x in range(len(labels))])
    ax.set_xticklabels([f"{lbl.upper()}\n({pipeline[lbl]['parcels']} parcels)" for lbl in labels])
    ax.set_yscale("log")
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.set_title("End-to-End Pipeline Breakdown by Dataset Scale", fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    return _export_fig(fig, filepath)


def plot_dispatch_map(filepath: str, plan: DispatchPlan) -> str:
    sc = plan.scenario
    net = sc.network
    fig, ax = plt.subplots(figsize=(8.8, 6.8))
    for u, v, _ in net.edge_list():
        if u in net.coordinates and v in net.coordinates:
            ax.plot(
                [net.coordinates[u][0], net.coordinates[v][0]],
                [net.coordinates[u][1], net.coordinates[v][1]],
                color="#cbd5e1",
                linewidth=1.2,
                zorder=1,
            )

    for idx, trip in enumerate(plan.trips):
        color = PALETTE[idx % len(PALETTE)]
        pts = [net.coordinates[n] for n in trip.expanded_road_path if n in net.coordinates]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=color,
            linewidth=2.5,
            alpha=0.88,
            label=f"Trip {trip.trip_index}: {trip.route_distance_km:.1f} km ({len(trip.loaded_parcels)} parcels)",
            zorder=2,
        )
        for seq_num, stop in enumerate(trip.visit_sequence[1:-1], 1):
            x, y = net.coordinates[stop]
            ax.annotate(
                str(seq_num),
                (x, y),
                color=color,
                fontsize=8.5,
                fontweight="bold",
                xytext=(5, 5),
                textcoords="offset points",
            )

    for nid, (x, y) in net.coordinates.items():
        if nid == sc.depot_node:
            ax.scatter([x], [y], marker="*", s=340, color="#0f172a", zorder=5)
        else:
            ax.scatter([x], [y], s=65, color="#ffffff", edgecolor="#1e293b", zorder=4)
        ax.annotate(net.node_label(nid), (x, y), fontsize=7.5, color="#1e293b", xytext=(4, -10), textcoords="offset points")

    ax.set_title(f"Courier Dispatch Routes — {sc.scenario_name} (Star = Depot)", fontweight="bold")
    ax.set_xlabel("X Coordinate (km)")
    ax.set_ylabel("Y Coordinate (km)")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    return _export_fig(fig, filepath)


def render_console_png(text: str, filepath: str, header_title: str, max_lines: int = 58) -> str:
    lines = text.strip("\n").split("\n")
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} additional lines saved in trace .txt)"]
    width_chars = max(len(line) for line in lines)
    fig_w = max(8.5, min(width_chars * 0.095 + 0.7, 16.5))
    fig_h = len(lines) * 0.15 + 1.0
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#0b1120")
    fig.text(0.015, 1 - 0.30 / fig_h, f"[TERMINAL TRACE] {header_title}", color="#38bdf8", family="monospace", fontsize=8.5, va="center")
    fig.text(0.015, 1 - 0.75 / fig_h, "\n".join(lines), color="#f1f5f9", family="monospace", fontsize=8, va="top", linespacing=1.25)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)
    return filepath


def generate_all_charts(bench_res: Dict[str, object], chart_dir: str) -> List[str]:
    if not HAS_MATPLOTLIB:
        return []
    saved = [
        plot_scaling_lines(
            os.path.join(chart_dir, "chart_sorting_scaling.png"),
            "Sorting Runtime vs Parcel Count",
            "Number of Parcels (N)",
            bench_res["sort_sizes"],
            bench_res["sort_data"],
            log_y=True,
        ),
        plot_scaling_lines(
            os.path.join(chart_dir, "chart_knapsack_scaling.png"),
            "0/1 Knapsack Runtime vs Parcel Count (W = 450 kg)",
            "Number of Parcels (N)",
            bench_res["knap_sizes"],
            bench_res["knap_data"],
            log_y=True,
        ),
        plot_scaling_lines(
            os.path.join(chart_dir, "chart_dijkstra_scaling.png"),
            "Dijkstra Shortest-Path Runtime: Binary Heap vs Linear Array",
            "Network Nodes (V)",
            bench_res["graph_sizes"],
            bench_res["dijk_data"],
            log_y=True,
        ),
        plot_scaling_lines(
            os.path.join(chart_dir, "chart_tsp_runtime.png"),
            "TSP Solver Runtime: Heuristics vs Exact Held-Karp DP",
            "Delivery Stops per Trip (K)",
            bench_res["tsp_k"],
            bench_res["tsp_times"],
            log_y=True,
        ),
        plot_tsp_optimality(
            os.path.join(chart_dir, "chart_tsp_quality.png"),
            bench_res["tsp_k"],
            bench_res["tsp_ratios"],
        ),
        plot_pipeline_bars(
            os.path.join(chart_dir, "chart_pipeline_breakdown.png"),
            bench_res["pipeline"],
        ),
    ]
    return saved
