"""
Phase 3A: Road Network Representation & Shortest-Path Solvers
Implements an adjacency-list weighted graph, binary min-heap Dijkstra O((V+E) log V),
and classic O(V^2) array-scan Dijkstra for Phase 4 empirical comparison.
"""

import heapq
from typing import Dict, List, Optional, Tuple

INFINITY = float("inf")


class RoadNetwork:
    """Undirected, non-negatively weighted road network stored as an adjacency list."""

    def __init__(self) -> None:
        self.adj: Dict[int, List[Tuple[int, float]]] = {}
        self.labels: Dict[int, str] = {}
        self.coordinates: Dict[int, Tuple[float, float]] = {}

    def register_node(
        self,
        node_id: int,
        label: Optional[str] = None,
        x: Optional[float] = None,
        y: Optional[float] = None,
    ) -> None:
        self.adj.setdefault(node_id, [])
        self.labels[node_id] = label if label else f"Node-{node_id}"
        if x is not None and y is not None:
            self.coordinates[node_id] = (float(x), float(y))

    def connect_nodes(self, u: int, v: int, distance_km: float) -> None:
        if distance_km < 0:
            raise ValueError("Road distances must be non-negative for Dijkstra's algorithm.")
        for node in (u, v):
            if node not in self.adj:
                self.register_node(node)
        self.adj[u].append((v, float(distance_km)))
        self.adj[v].append((u, float(distance_km)))

    @property
    def node_ids(self) -> List[int]:
        return sorted(self.adj.keys())

    def edge_list(self) -> List[Tuple[int, int, float]]:
        unique = set()
        result = []
        for u, neighbors in self.adj.items():
            for v, w in neighbors:
                edge = (min(u, v), max(u, v), w)
                if edge not in unique:
                    unique.add(edge)
                    result.append(edge)
        return sorted(result)

    def node_label(self, node_id: int) -> str:
        return self.labels.get(node_id, f"Node-{node_id}")

    def is_connected(self) -> bool:
        if not self.adj:
            return True
        start = next(iter(self.adj))
        visited = {start}
        stack = [start]
        while stack:
            curr = stack.pop()
            for nxt, _ in self.adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return len(visited) == len(self.adj)


def dijkstra_heap(
    network: RoadNetwork, source: int
) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    """
    Single-source shortest paths using a binary min-heap priority queue.
    Time Complexity: O((V + E) log V) | Space Complexity: O(V)
    """
    dist: Dict[int, float] = {n: INFINITY for n in network.adj}
    parent: Dict[int, Optional[int]] = {n: None for n in network.adj}
    dist[source] = 0.0
    pq: List[Tuple[float, int]] = [(0.0, source)]

    while pq:
        curr_d, u = heapq.heappop(pq)
        if curr_d > dist[u]:
            continue
        for v, weight in network.adj[u]:
            cand = curr_d + weight
            if cand < dist[v]:
                dist[v] = cand
                parent[v] = u
                heapq.heappush(pq, (cand, v))

    return dist, parent


def dijkstra_linear(
    network: RoadNetwork, source: int
) -> Tuple[Dict[int, float], Dict[int, Optional[int]]]:
    """
    Classic O(V^2) Dijkstra without a priority queue, included for Phase 4 benchmarking.
    """
    dist: Dict[int, float] = {n: INFINITY for n in network.adj}
    parent: Dict[int, Optional[int]] = {n: None for n in network.adj}
    dist[source] = 0.0
    settled = set()

    for _ in range(len(network.adj)):
        u = None
        best = INFINITY
        for node in network.adj:
            if node not in settled and dist[node] < best:
                u, best = node, dist[node]
        if u is None:
            break
        settled.add(u)
        for v, weight in network.adj[u]:
            if dist[u] + weight < dist[v]:
                dist[v] = dist[u] + weight
                parent[v] = u

    return dist, parent


def trace_shortest_path(
    parent: Dict[int, Optional[int]], source: int, target: int
) -> List[int]:
    """Reconstructs the exact sequence of road intersections from source to target."""
    if source == target:
        return [source]
    path: List[int] = []
    curr: Optional[int] = target
    while curr is not None:
        path.append(curr)
        if curr == source:
            break
        curr = parent[curr]
    if not path or path[-1] != source:
        return []
    path.reverse()
    return path
