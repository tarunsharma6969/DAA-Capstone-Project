"""
Integrated Multi-Trip Courier Dispatcher
Orchestrates Sorting -> 0/1 Knapsack DP -> Dijkstra -> Nearest-Neighbor TSP across trips
until all feasible parcels are dispatched.
"""

import time
from dataclasses import replace
from typing import List
from .domain import DispatchPlan, DispatchScenario, DispatchTrip, Parcel
from .loader_dp import solve_knapsack_2d
from .prioritizer import prioritize_parcels
from .tour_router import (
    compute_stop_matrix,
    compute_tour_km,
    expand_full_road_path,
    held_karp_exact_tsp,
    improve_route_2opt,
    nearest_neighbor_route,
    simulate_trip_schedule,
)

PIPELINE_STAGES = ("sorting", "knapsack", "dijkstra", "tsp")


def _apply_deadline_urgency(parcels: List[Parcel], current_hour: float) -> List[Parcel]:
    """Boosts priority value for parcels due within 5 hours so DP loads urgent cargo first."""
    return [
        replace(p, priority_value=p.priority_value * 4)
        if p.deadline_hours <= current_hour + 5.0
        else p
        for p in parcels
    ]


def build_dispatch_plan(
    scenario: DispatchScenario,
    sort_algo: str = "merge",
    capture_dp_trace: bool = False,
    exact_tsp_cap: int = 10,
    urgency_weighting: bool = True,
) -> DispatchPlan:
    timings = {stage: 0.0 for stage in PIPELINE_STAGES}

    t0 = time.perf_counter()
    ordered_parcels = prioritize_parcels(scenario.parcels, algorithm=sort_algo)
    timings["sorting"] = time.perf_counter() - t0

    oversized = [p for p in ordered_parcels if p.weight_kg > scenario.vehicle_capacity_kg]
    pending = [p for p in ordered_parcels if p.weight_kg <= scenario.vehicle_capacity_kg]

    trips: List[DispatchTrip] = []
    shift_clock = 0.0

    while pending:
        t0 = time.perf_counter()
        candidates = _apply_deadline_urgency(pending, shift_clock) if urgency_weighting else pending
        pack_res = solve_knapsack_2d(
            candidates,
            scenario.vehicle_capacity_kg,
            retain_table=(capture_dp_trace and len(trips) == 0),
        )
        timings["knapsack"] += time.perf_counter() - t0

        if not pack_res.chosen_parcels:
            break

        original_map = {p.parcel_id: p for p in pending}
        chosen = [original_map[p.parcel_id] for p in pack_res.chosen_parcels]
        chosen_ids = {p.parcel_id for p in chosen}
        pending = [p for p in pending if p.parcel_id not in chosen_ids]

        stops = sorted({p.destination for p in chosen})

        t0 = time.perf_counter()
        dist_mat, path_mat = compute_stop_matrix(scenario.network, [scenario.depot_node] + stops)
        timings["dijkstra"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        nn_tour = nearest_neighbor_route(scenario.depot_node, stops, dist_mat)
        nn_km = compute_tour_km(nn_tour, dist_mat)
        full_path = expand_full_road_path(nn_tour, path_mat)
        timings["tsp"] += time.perf_counter() - t0

        opt2_tour = improve_route_2opt(nn_tour, dist_mat)
        opt2_km = compute_tour_km(opt2_tour, dist_mat)

        exact_km = None
        if exact_tsp_cap > 0 and len(stops) <= exact_tsp_cap:
            exact_km, _ = held_karp_exact_tsp(scenario.depot_node, stops, dist_mat, max_stops=exact_tsp_cap)

        depart = shift_clock + (scenario.hub_reload_mins / 60.0 if trips else 0.0)
        etas, ret_clock, late_list = simulate_trip_schedule(
            nn_tour,
            dist_mat,
            chosen,
            depart,
            scenario.avg_speed_kmph,
            scenario.drop_service_mins,
        )
        shift_clock = ret_clock

        trips.append(
            DispatchTrip(
                trip_index=len(trips) + 1,
                loaded_parcels=chosen,
                total_load_kg=sum(p.weight_kg for p in chosen),
                total_priority_value=sum(p.priority_value for p in chosen),
                dp_table_snapshot=pack_res.dp_table,
                customer_stops=stops,
                visit_sequence=nn_tour,
                expanded_road_path=full_path,
                route_distance_km=nn_km,
                two_opt_distance_km=opt2_km,
                exact_tsp_distance_km=exact_km,
                departure_hour=depart,
                return_hour=ret_clock,
                stop_eta_hours=etas,
                missed_deadlines=late_list,
            )
        )

    return DispatchPlan(
        scenario=scenario,
        prioritized_parcels=ordered_parcels,
        trips=trips,
        oversized_parcels=oversized,
        stage_timings_sec=timings,
    )
