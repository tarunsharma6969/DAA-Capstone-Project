"""
Phase 4: Multi-Scale Empirical Benchmarking & Optimization Analysis
"""

import csv
import os
import random
import time
from typing import Callable, Dict, List, Optional
from .dispatcher import PIPELINE_STAGES, build_dispatch_plan
from .domain import Parcel
from .io_manager import generate_random_network, load_scenario_json
from .loader_dp import solve_knapsack_1d, solve_knapsack_2d, solve_knapsack_bruteforce, solve_knapsack_greedy
from .network import dijkstra_heap, dijkstra_linear
from .prioritizer import SORT_REGISTRY, urgency_sort_key
from .tour_router import (
    compute_stop_matrix,
    compute_tour_km,
    held_karp_exact_tsp,
    improve_route_2opt,
    nearest_neighbor_route,
)


def measure_min_seconds(fn: Callable[[], object], repeats: int = 3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _sample_parcels(count: int, seed: int = 77) -> List[Parcel]:
    rng = random.Random(seed)
    return [
        Parcel(
            parcel_id=f"P{i:05d}",
            destination=rng.randint(1, 49),
            weight_kg=rng.randint(1, 15),
            priority_value=rng.randint(10, 90),
            deadline_hours=round(rng.uniform(1.0, 36.0), 1),
            tier=rng.randint(1, 5),
        )
        for i in range(count)
    ]


def execute_all_benchmarks(data_dir: str, out_csv_dir: str) -> Dict[str, object]:
    os.makedirs(out_csv_dir, exist_ok=True)

    # 1. Sorting Scaling
    sort_sizes = [100, 500, 1000, 2500, 5000, 10000]
    sort_data: Dict[str, List[Optional[float]]] = {name: [] for name in SORT_REGISTRY}
    for n in sort_sizes:
        items = _sample_parcels(n)
        for name, fn in SORT_REGISTRY.items():
            if name == "insertion" and n > 2500:
                sort_data[name].append(None)
                continue
            sort_data[name].append(measure_min_seconds(lambda: fn(items, key=urgency_sort_key), repeats=3))

    # 2. Knapsack 2D vs 1D vs Greedy
    knap_sizes = [25, 75, 150, 300, 600, 1000]
    knap_cap = 450
    knap_data = {"2D Tabular DP": [], "1D Space-Optimized DP": [], "Greedy Value/Weight": []}
    for n in knap_sizes:
        items = _sample_parcels(n)
        knap_data["2D Tabular DP"].append(measure_min_seconds(lambda: solve_knapsack_2d(items, knap_cap)))
        knap_data["1D Space-Optimized DP"].append(measure_min_seconds(lambda: solve_knapsack_1d(items, knap_cap)))
        knap_data["Greedy Value/Weight"].append(measure_min_seconds(lambda: solve_knapsack_greedy(items, knap_cap)))

    # Knapsack Optimality Check (100 random trials)
    dp_exact_hits = 0
    greedy_pct_sum = 0.0
    for trial in range(100):
        items = _sample_parcels(13, seed=trial + 200)
        opt = solve_knapsack_bruteforce(items, 40).optimal_value
        dp_v = solve_knapsack_2d(items, 40).optimal_value
        gr_v = solve_knapsack_greedy(items, 40).optimal_value
        dp_exact_hits += int(dp_v == opt)
        greedy_pct_sum += (gr_v / opt) if opt > 0 else 1.0

    # 3. Dijkstra Heap vs Linear Array
    graph_sizes = [50, 150, 300, 600, 1000]
    dijk_data = {"Binary Heap O((V+E) log V)": [], "Linear Scan O(V^2)": []}
    for v_cnt in graph_sizes:
        net = generate_random_network(v_cnt, seed=19)
        dijk_data["Binary Heap O((V+E) log V)"].append(measure_min_seconds(lambda: dijkstra_heap(net, 0)))
        dijk_data["Linear Scan O(V^2)"].append(measure_min_seconds(lambda: dijkstra_linear(net, 0)))

    # 4. TSP Approximation vs Exact Held-Karp
    tsp_k = [5, 6, 7, 8, 9, 10, 11, 12]
    tsp_times = {"Nearest Neighbor": [], "NN + 2-Opt": [], "Held-Karp Exact": []}
    tsp_ratios = {"Nearest Neighbor": [], "NN + 2-Opt": []}
    for k in tsp_k:
        net = generate_random_network(k + 1, seed=31 + k)
        stops = list(range(1, k + 1))
        dmat, _ = compute_stop_matrix(net, [0] + stops)
        nn_t = nearest_neighbor_route(0, stops, dmat)
        opt2_t = improve_route_2opt(nn_t, dmat)
        tsp_times["Nearest Neighbor"].append(measure_min_seconds(lambda: nearest_neighbor_route(0, stops, dmat)))
        tsp_times["NN + 2-Opt"].append(measure_min_seconds(lambda: improve_route_2opt(nn_t, dmat)))
        tsp_times["Held-Karp Exact"].append(measure_min_seconds(lambda: held_karp_exact_tsp(0, stops, dmat), repeats=2))
        opt_len, _ = held_karp_exact_tsp(0, stops, dmat)
        tsp_ratios["Nearest Neighbor"].append(compute_tour_km(nn_t, dmat) / opt_len)
        tsp_ratios["NN + 2-Opt"].append(compute_tour_km(opt2_t, dmat) / opt_len)

    # 5. End-to-End Pipeline Across Small / Medium / Large Datasets
    pipeline_summary = {}
    for label in ("small", "medium", "large"):
        sc = load_scenario_json(os.path.join(data_dir, f"{label}_dataset.json"))
        plan = build_dispatch_plan(sc, exact_tsp_cap=10)
        pipeline_summary[label] = {
            "parcels": len(sc.parcels),
            "nodes": len(sc.network.node_ids),
            "trips": len(plan.trips),
            "timings": plan.stage_timings_sec,
        }

    # Export CSV logs
    with open(os.path.join(out_csv_dir, "sorting_benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n_parcels"] + list(sort_data.keys()))
        for idx, n in enumerate(sort_sizes):
            w.writerow([n] + [round(sort_data[k][idx] * 1000, 4) if sort_data[k][idx] is not None else "" for k in sort_data])

    with open(os.path.join(out_csv_dir, "knapsack_benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n_parcels"] + list(knap_data.keys()))
        for idx, n in enumerate(knap_sizes):
            w.writerow([n] + [round(knap_data[k][idx] * 1000, 4) for k in knap_data])

    with open(os.path.join(out_csv_dir, "dijkstra_benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["v_nodes"] + list(dijk_data.keys()))
        for idx, v_cnt in enumerate(graph_sizes):
            w.writerow([v_cnt] + [round(dijk_data[k][idx] * 1000, 4) for k in dijk_data])

    with open(os.path.join(out_csv_dir, "tsp_benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["k_stops", "nn_ms", "nn_2opt_ms", "held_karp_ms", "nn_ratio", "nn_2opt_ratio"])
        for idx, k in enumerate(tsp_k):
            w.writerow([
                k,
                round(tsp_times["Nearest Neighbor"][idx] * 1000, 4),
                round(tsp_times["NN + 2-Opt"][idx] * 1000, 4),
                round(tsp_times["Held-Karp Exact"][idx] * 1000, 4),
                round(tsp_ratios["Nearest Neighbor"][idx], 4),
                round(tsp_ratios["NN + 2-Opt"][idx], 4),
            ])

    with open(os.path.join(out_csv_dir, "pipeline_benchmark.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "parcels", "nodes", "trips", "sorting_ms", "knapsack_ms", "dijkstra_ms", "tsp_ms", "total_ms"])
        for lbl, info in pipeline_summary.items():
            t = info["timings"]
            tot = sum(t.values()) * 1000.0
            w.writerow([
                lbl,
                info["parcels"],
                info["nodes"],
                info["trips"],
                round(t["sorting"] * 1000, 4),
                round(t["knapsack"] * 1000, 4),
                round(t["dijkstra"] * 1000, 4),
                round(t["tsp"] * 1000, 4),
                round(tot, 4),
            ])

    return {
        "sort_sizes": sort_sizes,
        "sort_data": sort_data,
        "knap_sizes": knap_sizes,
        "knap_data": knap_data,
        "knap_quality": {
            "dp_exact_pct": dp_exact_hits,
            "greedy_avg_pct": round(greedy_pct_sum, 2),
        },
        "graph_sizes": graph_sizes,
        "dijk_data": dijk_data,
        "tsp_k": tsp_k,
        "tsp_times": tsp_times,
        "tsp_ratios": tsp_ratios,
        "pipeline": pipeline_summary,
    }


def format_benchmark_report(res: Dict[str, object]) -> str:
    lines = ["PHASE 4 — EMPIRICAL PERFORMANCE BENCHMARKS & OPTIMIZATION ANALYSIS", "=" * 80]

    lines.append("\n1. Sorting Algorithms (ms):")
    for idx, n in enumerate(res["sort_sizes"]):
        vals = " | ".join(
            f"{k}={res['sort_data'][k][idx]*1000:.3f}" if res["sort_data"][k][idx] is not None else f"{k}=N/A"
            for k in res["sort_data"]
        )
        lines.append(f"  N={n:<5} -> {vals}")

    lines.append("\n2. 0/1 Knapsack DP vs Space-Optimized 1D vs Greedy (Capacity = 450 kg, ms):")
    for idx, n in enumerate(res["knap_sizes"]):
        vals = " | ".join(f"{k}={res['knap_data'][k][idx]*1000:.3f}" for k in res["knap_data"])
        lines.append(f"  N={n:<4} -> {vals}")
    q = res["knap_quality"]
    lines.append(f"  Correctness (100 random trials): 2D DP Exact = {q['dp_exact_pct']}% | Greedy Avg = {q['greedy_avg_pct']}% of optimum")

    lines.append("\n3. Dijkstra Shortest Path: Binary Heap vs Linear Scan (ms):")
    for idx, v in enumerate(res["graph_sizes"]):
        vals = " | ".join(f"{k}={res['dijk_data'][k][idx]*1000:.3f}" for k in res["dijk_data"])
        lines.append(f"  V={v:<4} -> {vals}")

    lines.append("\n4. TSP Approximation vs Exact Held-Karp DP (ms & Tour Quality Ratio):")
    for idx, k in enumerate(res["tsp_k"]):
        nn_ms = res["tsp_times"]["Nearest Neighbor"][idx] * 1000
        opt2_ms = res["tsp_times"]["NN + 2-Opt"][idx] * 1000
        hk_ms = res["tsp_times"]["Held-Karp Exact"][idx] * 1000
        r_nn = res["tsp_ratios"]["Nearest Neighbor"][idx]
        r_2o = res["tsp_ratios"]["NN + 2-Opt"][idx]
        lines.append(f"  K={k:<2} -> NN={nn_ms:.3f}ms ({r_nn:.3f}x) | NN+2Opt={opt2_ms:.3f}ms ({r_2o:.3f}x) | HeldKarp={hk_ms:.3f}ms (1.000x)")

    lines.append("\n5. Integrated End-to-End Pipeline Scaling (ms):")
    for lbl, info in res["pipeline"].items():
        t = info["timings"]
        tot = sum(t.values()) * 1000
        lines.append(
            f"  {lbl:<6} (N={info['parcels']:<3}, V={info['nodes']:<3}, Trips={info['trips']:<2}) -> "
            f"Sort={t['sorting']*1000:.3f} | DP={t['knapsack']*1000:.3f} | Dijkstra={t['dijkstra']*1000:.3f} | TSP={t['tsp']*1000:.3f} | Total={tot:.3f} ms"
        )
    return "\n".join(lines)
