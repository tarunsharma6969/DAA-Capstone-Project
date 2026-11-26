# Smart Courier Dispatch & Route Planner

**Course:** Design & Analysis of Algorithms (`ETCCDA302`) — Capstone Assignment  
**Programme:** B.Tech CSE & Specializations, K.R. Mangalam University, Gurugram  
**Student:** Tarun Sharma | **Roll No:** 2501010034 | **Faculty:** Dr. Shweta Agarwal  

---

## 1. System Overview

The **Smart Courier Dispatch & Route Planner** is an integrated Python prototype that automates multi-trip courier dispatch by combining four core algorithmic paradigms:

1. **Parcel Prioritization (`core/prioritizer.py`):** Uses stable **Merge Sort** ($O(N \log N)$) to order shipments by delivery deadline (ascending), service tier (descending), and priority value (descending).
2. **Optimal Van Packing (`core/loader_dp.py`):** Applies bottom-up **0/1 Knapsack Dynamic Programming** ($O(N \cdot W)$) with backtracking to load the maximum-value subset of parcels within vehicle weight capacity $W$ on each trip.
3. **Shortest-Path Road Processing (`core/network.py`):** Models the road network as a weighted adjacency list and computes exact shortest road distances and intersection paths using **Dijkstra's Algorithm** with a binary min-heap ($O((V + E) \log V)$).
4. **Delivery Tour Optimization (`core/tour_router.py`):** Orders each trip's delivery stops into a closed depot tour using **Nearest-Neighbor TSP** ($O(K^2)$), refined with **2-Opt local search** and validated against **Held-Karp exact bitmask DP** ($O(K^2 2^K)$) on small stop sets.

---

## 2. Repository Structure

```text
tarun_courier_planner/
├── main.py                     # CLI entry point (run, benchmark, build-all)
├── build_datasets.py           # Generates small, medium, and large JSON scenarios
├── requirements.txt            # Optional matplotlib dependency for charts
├── core/
│   ├── domain.py               # Parcel, DispatchScenario, DispatchTrip, DispatchPlan models
│   ├── network.py              # Adjacency-list RoadNetwork, Heap & Linear Dijkstra
│   ├── prioritizer.py          # Merge, Quick, Heap, Insertion, and Timsort implementations
│   ├── loader_dp.py            # 2D & 1D 0/1 Knapsack DP, Greedy baseline, Brute-force checker
│   ├── tour_router.py          # Distance matrix, Nearest-Neighbor TSP, 2-Opt, Held-Karp, ETA sim
│   ├── dispatcher.py           # Multi-trip end-to-end orchestration pipeline
│   ├── io_manager.py           # JSON loader/validator & synthetic network generator
│   ├── reporter.py             # Phase 1–3 & Final Summary formatted console reports
│   ├── benchmarker.py          # Phase 4 multi-scale timing & optimality benchmarks
│   └── visualizer.py           # Matplotlib runtime plots, route maps & terminal PNG renders
├── datasets/
│   ├── small_dataset.json      # Gurugram / Sohna Rd hub scenario (11 nodes, 15 parcels)
│   ├── medium_dataset.json     # Regional grid scenario (35 nodes, 75 parcels)
│   └── large_dataset.json      # Metropolitan grid scenario (180 nodes, 450 parcels)
├── tests/
│   └── test_planner.py         # Automated unit tests (unittest)
├── docs/
│   └── VIVA_PREP.md            # Complexity reference & viva Q&A notes
└── artifacts/
    ├── benchmarks/             # CSV runtime logs across all 5 benchmark suites
    ├── charts/                 # PNG runtime scaling plots & Gurugram/NCR route maps
    ├── traces/                 # Complete text execution logs for all datasets
    └── terminal_renders/       # High-DPI terminal output PNG evidence for Phase 5
```

---

## 3. Execution Commands

```bash
# Install matplotlib (only required for charts and PNG renders)
pip install -r requirements.txt

# 1. Run end-to-end planner on the Gurugram small dataset (Phases 1–3 + Summary)
python main.py run --dataset datasets/small_dataset.json

# 2. Run on medium or large datasets
python main.py run --dataset datasets/medium_dataset.json
python main.py run --dataset datasets/large_dataset.json

# 3. Execute Phase 4 multi-scale benchmarks and generate charts
python main.py benchmark

# 4. Regenerate all traces, CSVs, charts, and terminal renders in artifacts/
python main.py build-all

# 5. Run automated unit tests
python -m unittest discover -s tests -v
```

---

## 4. Algorithmic Complexity & Optimization Notes

- **Sorting ($O(N \log N)$):** Merge Sort is selected over Quick Sort because its worst-case runtime is strictly $O(N \log N)$ and its stability preserves manifest arrival order on equal deadlines.
- **0/1 Knapsack ($O(N \cdot W)$):** 2D DP enables exact item backtracking and DP table inspection; a 1D rolling-array variant (`solve_knapsack_1d`) reduces memory from $O(N \cdot W)$ to $O(W)$ when only the optimal objective value is needed.
- **Dijkstra ($O((V + E) \log V)$):** Binary min-heap relaxation outperforms the $O(V^2)$ linear-scan variant by over $15	imes$ on sparse road graphs ($V = 1000$).
- **TSP Approximation ($O(K^2)$):** Nearest-Neighbor produces near-optimal tours in sub-millisecond time, and 2-Opt local search removes crossing segments to match Held-Karp exact lengths on small stop counts.
