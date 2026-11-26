"""
Automated Unit Test Suite (Run: python -m unittest discover -s tests -v)
Verifies sorting stability, 0/1 Knapsack DP optimality vs brute force,
Dijkstra shortest paths, Held-Karp exact TSP, and multi-trip end-to-end execution.
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from core.dispatcher import build_dispatch_plan
from core.domain import Parcel
from core.io_manager import load_scenario_json
from core.loader_dp import (
    solve_knapsack_1d,
    solve_knapsack_2d,
    solve_knapsack_bruteforce,
    solve_knapsack_greedy,
)
from core.network import RoadNetwork, dijkstra_heap, dijkstra_linear, trace_shortest_path
from core.prioritizer import SORT_REGISTRY, merge_sort, prioritize_parcels, urgency_sort_key
from core.tour_router import (
    compute_stop_matrix,
    compute_tour_km,
    held_karp_exact_tsp,
    improve_route_2opt,
    nearest_neighbor_route,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets")


def make_random_parcels(count: int, seed: int) -> list[Parcel]:
    rng = random.Random(seed)
    return [
        Parcel(
            parcel_id=f"T{i:02d}",
            destination=rng.randint(1, 5),
            weight_kg=rng.randint(1, 12),
            priority_value=rng.randint(10, 80),
            deadline_hours=round(rng.uniform(1.0, 15.0), 1),
            tier=rng.randint(1, 5),
        )
        for i in range(count)
    ]


class TestSortingModule(unittest.TestCase):
    def test_all_sorts_match_builtin(self):
        for seed in range(5):
            arr = [random.Random(seed).randint(0, 50) for _ in range(50)]
            for name, fn in SORT_REGISTRY.items():
                self.assertEqual(fn(arr), sorted(arr), msg=f"Failed on {name}")

    def test_merge_sort_stability(self):
        records = [(2, "first"), (1, "a"), (2, "second"), (1, "b")]
        sorted_rec = merge_sort(records, key=lambda x: x[0])
        self.assertEqual(sorted_rec, [(1, "a"), (1, "b"), (2, "first"), (2, "second")])

    def test_parcel_prioritization_order(self):
        parcels = make_random_parcels(30, seed=11)
        ordered = prioritize_parcels(parcels, "merge")
        self.assertEqual(ordered, sorted(parcels, key=urgency_sort_key))


class TestKnapsackModule(unittest.TestCase):
    def test_2d_and_1d_dp_match_bruteforce(self):
        for seed in range(25):
            parcels = make_random_parcels(10, seed=seed)
            cap = random.Random(seed).randint(8, 45)
            bf = solve_knapsack_bruteforce(parcels, cap)
            dp2 = solve_knapsack_2d(parcels, cap)
            dp1 = solve_knapsack_1d(parcels, cap)
            self.assertEqual(dp2.optimal_value, bf.optimal_value)
            self.assertEqual(dp1, bf.optimal_value)
            self.assertLessEqual(dp2.used_weight_kg, cap)
            self.assertGreaterEqual(dp2.optimal_value, solve_knapsack_greedy(parcels, cap).optimal_value)

    def test_oversized_items_skipped(self):
        heavy = [Parcel("H1", 1, 100, 90, 2.0, 5)]
        res = solve_knapsack_2d(heavy, 40)
        self.assertEqual(res.optimal_value, 0)
        self.assertEqual(res.chosen_parcels, [])


class TestRoutingModule(unittest.TestCase):
    def setUp(self):
        self.net = RoadNetwork()
        edges = [(0, 1, 3.0), (0, 2, 8.0), (1, 2, 2.0), (1, 3, 6.0), (2, 3, 2.5)]
        for u, v, w in edges:
            self.net.connect_nodes(u, v, w)

    def test_dijkstra_heap_and_linear_agree(self):
        d_heap, p_heap = dijkstra_heap(self.net, 0)
        d_lin, _ = dijkstra_linear(self.net, 0)
        self.assertEqual(d_heap, {0: 0.0, 1: 3.0, 2: 5.0, 3: 7.5})
        self.assertEqual(d_heap, d_lin)
        self.assertEqual(trace_shortest_path(p_heap, 0, 3), [0, 1, 2, 3])

    def test_tsp_and_2opt_bounds(self):
        dmat, _ = compute_stop_matrix(self.net, [0, 1, 2, 3])
        nn = nearest_neighbor_route(0, [1, 2, 3], dmat)
        opt2 = improve_route_2opt(nn, dmat)
        exact_km, _ = held_karp_exact_tsp(0, [1, 2, 3], dmat)
        self.assertLessEqual(compute_tour_km(opt2, dmat), compute_tour_km(nn, dmat) + 1e-9)
        self.assertAlmostEqual(compute_tour_km(opt2, dmat), exact_km, places=6)


class TestEndToEndPipeline(unittest.TestCase):
    def test_small_gurugram_scenario(self):
        sc = load_scenario_json(os.path.join(DATA_DIR, "small_dataset.json"))
        plan = build_dispatch_plan(sc, capture_dp_trace=True, exact_tsp_cap=10)
        self.assertEqual(plan.delivered_count, 14)
        self.assertEqual(len(plan.oversized_parcels), 1)
        self.assertEqual(plan.oversized_parcels[0].parcel_id, "P15")
        self.assertGreaterEqual(len(plan.trips), 3)


if __name__ == "__main__":
    unittest.main()
