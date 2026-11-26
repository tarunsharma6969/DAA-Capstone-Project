"""
Phase 2B: Optimal Vehicle Loading via 0/1 Knapsack Dynamic Programming
Provides:
- 2D Tabular 0/1 Knapsack DP with backtracking (exact optimal load + DP table trace)
- 1D Space-Optimized 0/1 Knapsack DP (O(W) memory)
- Value-to-Weight Greedy heuristic (for optimality gap comparison)
- Exact Brute-Force solver (for unit test & small-scale verification)
"""

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional
from .domain import Parcel


@dataclass
class PackingOutcome:
    optimal_value: int
    chosen_parcels: List[Parcel]
    used_weight_kg: int
    dp_table: Optional[List[List[int]]] = None


def solve_knapsack_2d(
    parcels: List[Parcel], capacity_kg: int, retain_table: bool = False
) -> PackingOutcome:
    """
    Bottom-up 2D Dynamic Programming for 0/1 Knapsack.
    Time Complexity: O(N * W) | Space Complexity: O(N * W)
    """
    n = len(parcels)
    dp = [[0] * (capacity_kg + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w_i = parcels[i - 1].weight_kg
        v_i = parcels[i - 1].priority_value
        prev_row = dp[i - 1]
        curr_row = dp[i]
        for w in range(capacity_kg + 1):
            best = prev_row[w]
            if w_i <= w:
                take = prev_row[w - w_i] + v_i
                if take > best:
                    best = take
            curr_row[w] = best

    chosen: List[Parcel] = []
    rem_w = capacity_kg
    for i in range(n, 0, -1):
        if dp[i][rem_w] != dp[i - 1][rem_w]:
            item = parcels[i - 1]
            chosen.append(item)
            rem_w -= item.weight_kg
    chosen.reverse()

    return PackingOutcome(
        optimal_value=dp[n][capacity_kg],
        chosen_parcels=chosen,
        used_weight_kg=sum(p.weight_kg for p in chosen),
        dp_table=dp if retain_table else None,
    )


def solve_knapsack_1d(parcels: List[Parcel], capacity_kg: int) -> int:
    """Space-optimized O(W) 0/1 Knapsack computing maximum achievable priority value."""
    dp = [0] * (capacity_kg + 1)
    for p in parcels:
        for w in range(capacity_kg, p.weight_kg - 1, -1):
            cand = dp[w - p.weight_kg] + p.priority_value
            if cand > dp[w]:
                dp[w] = cand
    return dp[capacity_kg]


def solve_knapsack_greedy(parcels: List[Parcel], capacity_kg: int) -> PackingOutcome:
    """Greedy density (value/weight) baseline — fast O(N log N) but suboptimal for 0/1 items."""
    ranked = sorted(parcels, key=lambda p: (-p.priority_value / p.weight_kg, p.parcel_id))
    chosen: List[Parcel] = []
    used = 0
    for p in ranked:
        if used + p.weight_kg <= capacity_kg:
            chosen.append(p)
            used += p.weight_kg
    return PackingOutcome(
        optimal_value=sum(p.priority_value for p in chosen),
        chosen_parcels=chosen,
        used_weight_kg=used,
    )


def solve_knapsack_bruteforce(parcels: List[Parcel], capacity_kg: int) -> PackingOutcome:
    """Exhaustive 2^N subset check for small-N correctness validation."""
    if len(parcels) > 20:
        raise ValueError("Brute-force verification is capped at 20 parcels.")
    best = PackingOutcome(0, [], 0)
    for r in range(len(parcels) + 1):
        for subset in combinations(parcels, r):
            wt = sum(p.weight_kg for p in subset)
            val = sum(p.priority_value for p in subset)
            if wt <= capacity_kg and val > best.optimal_value:
                best = PackingOutcome(val, list(subset), wt)
    return best


def render_dp_table(
    parcels: List[Parcel], table: List[List[int]], capacity_kg: int, col_step: int = 5
) -> str:
    """Formats a readable slice of the 2D DP table for console reports."""
    cols = list(range(0, capacity_kg + 1, col_step))
    if cols[-1] != capacity_kg:
        cols.append(capacity_kg)
    header = f"{'Parcel (w,v)':<16}" + "".join(f"{c:>5}" for c in cols)
    lines = [
        f"0/1 Knapsack DP Table (columns sampled every {col_step} kg):",
        header,
        "-" * len(header),
    ]
    for i, row in enumerate(table):
        tag = "(empty)" if i == 0 else f"{parcels[i - 1].parcel_id} ({parcels[i - 1].weight_kg},{parcels[i - 1].priority_value})"
        lines.append(f"{tag:<16}" + "".join(f"{row[c]:>5}" for c in cols))
    return "\n".join(lines)
