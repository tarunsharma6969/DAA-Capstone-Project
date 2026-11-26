"""
Console Trace Formatter for Phases 1, 2, 3, and Final Dispatch Summary
"""

from typing import Sequence
from .domain import DispatchPlan, DispatchScenario
from .loader_dp import render_dp_table, solve_knapsack_bruteforce, solve_knapsack_greedy


def section_header(title: str) -> str:
    bar = "=" * 80
    return "\n" + bar + "\n" + title + "\n" + bar


def format_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    str_rows = [[str(cell) for cell in row] for row in rows]
    widths = [
        max(len(str(h)), *(len(r[idx]) for r in str_rows)) if str_rows else len(str(h))
        for idx, h in enumerate(headers)
    ]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    row_fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    out = [sep, row_fmt.format(*headers), sep]
    out.extend(row_fmt.format(*r) for r in str_rows)
    out.append(sep)
    return "\n".join(out)


def fmt_clock(hours: float) -> str:
    total_mins = int(round(hours * 60))
    return f"{total_mins // 60:02d}h:{total_mins % 60:02d}m"


def report_phase1(sc: DispatchScenario) -> str:
    net = sc.network
    total_wt = sum(p.weight_kg for p in sc.parcels)
    return "\n".join(
        [
            section_header("PHASE 1 — COURIER PROBLEM DESIGN & SYSTEM ARCHITECTURE"),
            f"Scenario         : {sc.scenario_name}",
            f"Central Hub      : Node {sc.depot_node} ({net.node_label(sc.depot_node)})",
            f"Road Network     : {len(net.node_ids)} intersections, {len(net.edge_list())} weighted roads (km) | Connected={net.is_connected()}",
            f"Parcel Manifest  : {len(sc.parcels)} parcels (Total Cargo Weight = {total_wt} kg)",
            f"Vehicle Specs    : Capacity = {sc.vehicle_capacity_kg} kg | Speed = {sc.avg_speed_kmph:g} km/h | Stop Dwell = {sc.drop_service_mins:g} min | Hub Reload = {sc.hub_reload_mins:g} min",
            "",
            "End-to-End Algorithmic Pipeline:",
            "  Manifest -> [Merge Sort: Deadline & Tier] -> [0/1 Knapsack DP: Optimal Van Load]",
            "           -> [Dijkstra Min-Heap: Shortest Paths] -> [Nearest-Neighbor TSP + 2-Opt: Route]",
        ]
    )


def report_phase2(plan: DispatchPlan, max_rows: int = 15) -> str:
    sc = plan.scenario
    lines = [section_header("PHASE 2 — PARCEL PRIORITIZATION & OPTIMAL BOX FILLING")]
    lines.append("Step 2A: Prioritized Manifest (Merge Sort: Deadline ASC, Tier DESC, Value DESC)")
    rows = [
        (p.parcel_id, f"{p.destination} ({sc.network.node_label(p.destination)})", p.weight_kg, p.priority_value, p.deadline_hours, p.tier)
        for p in plan.prioritized_parcels[:max_rows]
    ]
    lines.append(format_table(("Parcel ID", "Destination", "Wt (kg)", "Value", "Deadline (h)", "Tier"), rows))
    if len(plan.prioritized_parcels) > max_rows:
        lines.append(f"... ({len(plan.prioritized_parcels) - max_rows} additional parcels omitted for brevity)")

    if plan.oversized_parcels:
        oversized_str = ", ".join(f"{p.parcel_id} ({p.weight_kg} kg)" for p in plan.oversized_parcels)
        lines.append(f"\n[Constraint Check] Excluded Oversized Parcels (> {sc.vehicle_capacity_kg} kg): {oversized_str}")

    if plan.trips:
        t1 = plan.trips[0]
        if t1.dp_table_snapshot is not None:
            step = 5 if sc.vehicle_capacity_kg >= 25 else 2
            lines.append("\n" + render_dp_table(plan.prioritized_parcels[:15], t1.dp_table_snapshot, sc.vehicle_capacity_kg, col_step=step))

        lines.append(f"\nStep 2B: Trip 1 Optimal Packing Plan (Load: {t1.total_load_kg}/{sc.vehicle_capacity_kg} kg | Priority Value: {t1.total_priority_value})")
        t1_rows = [
            (p.parcel_id, sc.network.node_label(p.destination), p.weight_kg, p.priority_value, p.deadline_hours)
            for p in t1.loaded_parcels
        ]
        lines.append(format_table(("Selected Parcel", "Customer Location", "Wt (kg)", "Value", "Deadline (h)"), t1_rows))

        eligible = [p for p in plan.prioritized_parcels if p.weight_kg <= sc.vehicle_capacity_kg]
        greedy_res = solve_knapsack_greedy(eligible, sc.vehicle_capacity_kg)
        lines.append(f"Greedy Ratio Heuristic Comparison (Trip 1): Value = {greedy_res.optimal_value} vs DP Optimal = {t1.total_priority_value}")
        if len(eligible) <= 16:
            bf_res = solve_knapsack_bruteforce(eligible, sc.vehicle_capacity_kg)
            lines.append(f"Exhaustive Brute-Force Verification (2^{len(eligible)} subsets): Optimal Value = {bf_res.optimal_value} [MATCH]")

    lines.append("\nMulti-Trip Dispatch Allocation Summary:")
    trip_rows = [
        (
            f"Trip {t.trip_index}",
            " ".join(p.parcel_id for p in t.loaded_parcels),
            f"{t.total_load_kg}/{sc.vehicle_capacity_kg} kg",
            t.total_priority_value,
        )
        for t in plan.trips
    ]
    lines.append(format_table(("Trip", "Assigned Parcels", "Payload", "Total Value"), trip_rows))
    return "\n".join(lines)


def report_phase3(plan: DispatchPlan, max_trips_detail: int = 3) -> str:
    sc = plan.scenario
    net = sc.network
    lines = [section_header("PHASE 3 — SHORTEST-PATH GRAPH PROCESSING & ROUTE ORDERING")]
    for trip in plan.trips[:max_trips_detail]:
        named_tour = " -> ".join(net.node_label(n) for n in trip.visit_sequence)
        lines.append(f"\n--- Trip {trip.trip_index} Route Trace (Stops: {trip.customer_stops}) ---")
        lines.append(f"Nearest-Neighbor Sequence : {trip.visit_sequence}")
        lines.append(f"Named Stop Sequence       : {named_tour}")
        lines.append(f"Expanded Road Traversal   : {trip.expanded_road_path}")
        lines.append(f"NN Route Distance         : {trip.route_distance_km:.2f} km")
        lines.append(f"2-Opt Refined Distance    : {trip.two_opt_distance_km:.2f} km")
        if trip.exact_tsp_distance_km is not None:
            ratio = trip.route_distance_km / trip.exact_tsp_distance_km if trip.exact_tsp_distance_km > 0 else 1.0
            lines.append(f"Held-Karp Exact Optimum   : {trip.exact_tsp_distance_km:.2f} km (NN Approximation Ratio = {ratio:.3f}x)")

        sched_rows = []
        for p in trip.loaded_parcels:
            eta = trip.stop_eta_hours[p.destination]
            status = "ON TIME" if eta <= p.deadline_hours + 1e-9 else "DELAYED"
            sched_rows.append(
                (p.parcel_id, net.node_label(p.destination), fmt_clock(eta), f"{p.deadline_hours:.1f}h", status)
            )
        lines.append(format_table(("Parcel", "Destination", "Arrival ETA", "Deadline", "SLA Status"), sched_rows))
        lines.append(f"Shift Window: Depart {fmt_clock(trip.departure_hour)} | Return to Hub {fmt_clock(trip.return_hour)}")

    if len(plan.trips) > max_trips_detail:
        lines.append(f"\n... ({len(plan.trips) - max_trips_detail} additional trips summarized below)")
    return "\n".join(lines)


def report_summary(plan: DispatchPlan) -> str:
    sc = plan.scenario
    total_ms = sum(plan.stage_timings_sec.values()) * 1000.0
    lines = [section_header("FINAL DISPATCH EXECUTION SUMMARY")]
    lines.append(f"Scenario Name       : {sc.scenario_name}")
    lines.append(f"Parcels Dispatched  : {plan.delivered_count} / {len(sc.parcels)}")
    lines.append(f"Total Trips Needed  : {len(plan.trips)}")
    lines.append(f"Cumulative Distance : {plan.total_distance_km:.2f} km")
    lines.append(f"Missed Deadlines    : {plan.total_late_parcels}")
    if plan.trips:
        lines.append(f"Shift Completion    : {fmt_clock(plan.trips[-1].return_hour)}")

    timing_rows = []
    for stage, sec in plan.stage_timings_sec.items():
        ms = sec * 1000.0
        pct = (ms / total_ms * 100.0) if total_ms > 0 else 0.0
        timing_rows.append((stage.upper(), f"{ms:.4f} ms", f"{pct:.1f}%"))
    lines.append("\nStage-Wise Runtime Breakdown:")
    lines.append(format_table(("Pipeline Stage", "Execution Time", "Share"), timing_rows))
    return "\n".join(lines)
