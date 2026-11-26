"""
Phase 3B: Delivery Route Optimization
Implements:
- All-pairs shortest distance matrix over required stops via Dijkstra
- Nearest-Neighbor TSP heuristic O(K^2)
- 2-Opt local search refinement O(K^2) per pass
- Held-Karp exact bitmask DP O(K^2 * 2^K) for small-stop optimality verification
- Delivery ETA & deadline compliance simulation
"""

from typing import Dict, List, Sequence, Tuple
from .domain import Parcel
from .network import INFINITY, RoadNetwork, dijkstra_heap, trace_shortest_path

DistanceMatrix = Dict[Tuple[int, int], float]
PathMatrix = Dict[Tuple[int, int], List[int]]


def compute_stop_matrix(
    network: RoadNetwork, active_nodes: Sequence[int]
) -> Tuple[DistanceMatrix, PathMatrix]:
    """Runs Dijkstra from each active stop to build exact road distances and physical paths."""
    dist_mat: DistanceMatrix = {}
    path_mat: PathMatrix = {}
    for src in active_nodes:
        dists, parents = dijkstra_heap(network, src)
        for dst in active_nodes:
            if dists[dst] == INFINITY:
                raise ValueError(f"Stop {dst} is disconnected from stop {src}.")
            dist_mat[(src, dst)] = dists[dst]
            path_mat[(src, dst)] = trace_shortest_path(parents, src, dst)
    return dist_mat, path_mat


def compute_tour_km(tour: Sequence[int], dist_mat: DistanceMatrix) -> float:
    return sum(dist_mat[(tour[i], tour[i + 1])] for i in range(len(tour) - 1))


def expand_full_road_path(tour: Sequence[int], path_mat: PathMatrix) -> List[int]:
    """Stitches consecutive stop-to-stop shortest paths into a complete road traversal."""
    if not tour:
        return []
    full = [tour[0]]
    for i in range(len(tour) - 1):
        leg = path_mat[(tour[i], tour[i + 1])]
        full.extend(leg[1:])
    return full


def nearest_neighbor_route(
    depot: int, stops: Sequence[int], dist_mat: DistanceMatrix
) -> List[int]:
    """
    Greedy Nearest-Neighbor TSP approximation starting and ending at `depot`.
    Time Complexity: O(K^2) for K unique stops.
    """
    unvisited = set(stops) - {depot}
    route = [depot]
    curr = depot
    while unvisited:
        nxt = min(unvisited, key=lambda s: (dist_mat[(curr, s)], s))
        route.append(nxt)
        unvisited.remove(nxt)
        curr = nxt
    route.append(depot)
    return route


def improve_route_2opt(tour: Sequence[int], dist_mat: DistanceMatrix) -> List[int]:
    """2-Opt edge-swap local search to eliminate route crossings while keeping depot fixed."""
    cycle = list(tour[:-1])
    n = len(cycle)
    if n < 4:
        return list(tour)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = cycle[i - 1], cycle[i]
                c, d = cycle[j], cycle[(j + 1) % n]
                gain = (dist_mat[(a, c)] + dist_mat[(b, d)]) - (dist_mat[(a, b)] + dist_mat[(c, d)])
                if gain < -1e-9:
                    cycle[i : j + 1] = reversed(cycle[i : j + 1])
                    improved = True
    return cycle + [cycle[0]]


def held_karp_exact_tsp(
    depot: int, stops: Sequence[int], dist_mat: DistanceMatrix, max_stops: int = 12
) -> Tuple[float, List[int]]:
    """Exact bitmask DP for TSP (O(K^2 * 2^K)), used to evaluate approximation quality."""
    targets = [s for s in stops if s != depot]
    k = len(targets)
    if k == 0:
        return 0.0, [depot, depot]
    if k > max_stops:
        raise ValueError(f"Held-Karp exact solver supports up to {max_stops} stops (received {k}).")

    num_masks = 1 << k
    dp = [[INFINITY] * k for _ in range(num_masks)]
    parent = [[-1] * k for _ in range(num_masks)]

    for j in range(k):
        dp[1 << j][j] = dist_mat[(depot, targets[j])]

    for mask in range(num_masks):
        for j in range(k):
            if not ((mask >> j) & 1) or dp[mask][j] == INFINITY:
                continue
            for nxt in range(k):
                if (mask >> nxt) & 1:
                    continue
                nmask = mask | (1 << nxt)
                cand = dp[mask][j] + dist_mat[(targets[j], targets[nxt])]
                if cand < dp[nmask][nxt]:
                    dp[nmask][nxt] = cand
                    parent[nmask][nxt] = j

    best_len = INFINITY
    last_idx = -1
    full_mask = num_masks - 1
    for j in range(k):
        total = dp[full_mask][j] + dist_mat[(targets[j], depot)]
        if total < best_len:
            best_len = total
            last_idx = j

    ordered: List[int] = []
    mask = full_mask
    idx = last_idx
    while idx != -1:
        ordered.append(targets[idx])
        prev = parent[mask][idx]
        mask ^= 1 << idx
        idx = prev
    ordered.reverse()
    return best_len, [depot] + ordered + [depot]


def simulate_trip_schedule(
    tour: Sequence[int],
    dist_mat: DistanceMatrix,
    parcels: Sequence[Parcel],
    start_hour: float,
    speed_kmph: float,
    service_mins: float,
) -> Tuple[Dict[int, float], float, List[Parcel]]:
    """Simulates vehicle travel, stop dwell times, customer ETAs, and deadline compliance."""
    clock = start_hour
    eta_by_node: Dict[int, float] = {}
    for i in range(len(tour) - 1):
        u, v = tour[i], tour[i + 1]
        clock += dist_mat[(u, v)] / speed_kmph
        if v != tour[0]:
            eta_by_node[v] = clock
            clock += service_mins / 60.0
    late = [p for p in parcels if eta_by_node[p.destination] > p.deadline_hours + 1e-9]
    return eta_by_node, clock, late
