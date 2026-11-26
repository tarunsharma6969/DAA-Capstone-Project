# Viva & Demonstration Guide — Smart Courier Dispatch & Route Planner

**Student:** Tarun Sharma | **Roll No:** 2501010034 | **Course:** Design & Analysis of Algorithms (`ETCCDA302`)

---

## 1. Quick-Reference Complexity Summary

| Component | Algorithm | Time Complexity | Space Complexity | Key Justification |
| :--- | :--- | :--- | :--- | :--- |
| **Prioritization** | Merge Sort | $O(N \log N)$ | $O(N)$ | Deterministic worst-case $O(N \log N)$ and **stable** tie-breaking for equal deadlines. |
| **Box Loading** | 0/1 Knapsack DP | $O(N \cdot W)$ | $O(N \cdot W)$ or $O(W)$ | Exact global optimum for discrete weights; greedy by value/weight ratio can fail optimality. |
| **Shortest Paths** | Dijkstra (Min-Heap) | $O((V + E) \log V)$ | $O(V + E)$ | Non-negative road distances; sparse road graphs benefit from heap vs $O(V^2)$ array scan. |
| **Tour Ordering** | Nearest-Neighbor TSP | $O(K^2)$ | $O(K^2)$ | TSP is NP-hard; NN builds a tour in polynomial time, refined via 2-Opt edge swaps. |

---

## 2. Anticipated Viva Questions & Answers

1. **Why not use Greedy (Value/Weight ratio) instead of 0/1 Knapsack DP?**
   - Parcels cannot be split (0/1 constraint). A high-ratio small parcel can block two medium parcels whose combined priority value is higher. Our benchmark across 100 random trials proves 2D DP achieves **100% exact optimality**, whereas greedy averages ~96–98%.
2. **Why Merge Sort over Quick Sort?**
   - Merge Sort guarantees $O(N \log N)$ even on already-sorted or reverse-sorted manifests and preserves relative input order (**stability**) when two parcels share the exact same deadline and tier.
3. **Why run Dijkstra before Nearest-Neighbor TSP?**
   - Customer stops are vertices in a road network, not connected by straight Euclidean lines. Running Dijkstra from each active stop constructs the true shortest-path distance matrix and lets us reconstruct the exact road intersections (`expanded_road_path`).
4. **How does 2-Opt improve Nearest-Neighbor TSP?**
   - Nearest-Neighbor makes greedy local jumps that occasionally cross paths near the end of a tour. 2-Opt checks pairs of non-adjacent edges $(a,b)$ and $(c,d)$ and reverses the sub-route between $b$ and $c$ whenever $d(a,c) + d(b,d) < d(a,b) + d(c,d)$.
5. **What happens if a parcel exceeds vehicle capacity?**
   - During pre-filtering in `dispatcher.py`, any parcel with `weight_kg > vehicle_capacity_kg` (such as `P15` at 55 kg in `small_dataset.json`) is flagged in `oversized_parcels` so the multi-trip loop never enters an infinite loop.
