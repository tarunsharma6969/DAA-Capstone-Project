"""
Phase 1: Core Domain Entities
Defines immutable Parcel records, DispatchScenario configuration, and Trip/Plan outputs.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Parcel:
    """Represents a single customer shipment awaiting dispatch."""
    parcel_id: str
    destination: int
    weight_kg: int          # Integer weight required for tabular 0/1 Knapsack DP
    priority_value: int     # Business urgency / value score
    deadline_hours: float   # Max allowable delivery time (hours from initial shift start)
    tier: int               # Service tier: 1 (Standard) .. 5 (Critical)


@dataclass
class DispatchScenario:
    """Complete problem instance: road network, depot rules, vehicle specs, and parcel manifest."""
    scenario_name: str
    network: "RoadNetwork"
    parcels: List[Parcel]
    depot_node: int = 0
    vehicle_capacity_kg: int = 45
    avg_speed_kmph: float = 32.0
    drop_service_mins: float = 5.0
    hub_reload_mins: float = 10.0


@dataclass
class DispatchTrip:
    """Execution summary for one full dispatch cycle (load -> route -> return to hub)."""
    trip_index: int
    loaded_parcels: List[Parcel]
    total_load_kg: int
    total_priority_value: int
    dp_table_snapshot: Optional[List[List[int]]]
    customer_stops: List[int]
    visit_sequence: List[int]
    expanded_road_path: List[int]
    route_distance_km: float
    two_opt_distance_km: float
    exact_tsp_distance_km: Optional[float]
    departure_hour: float
    return_hour: float
    stop_eta_hours: Dict[int, float]
    missed_deadlines: List[Parcel]


@dataclass
class DispatchPlan:
    """End-to-end multi-trip dispatch plan and stage-wise runtime telemetry."""
    scenario: DispatchScenario
    prioritized_parcels: List[Parcel]
    trips: List[DispatchTrip]
    oversized_parcels: List[Parcel]
    stage_timings_sec: Dict[str, float] = field(default_factory=dict)

    @property
    def delivered_count(self) -> int:
        return sum(len(t.loaded_parcels) for t in self.trips)

    @property
    def total_distance_km(self) -> float:
        return sum(t.route_distance_km for t in self.trips)

    @property
    def total_late_parcels(self) -> int:
        return sum(len(t.missed_deadlines) for t in self.trips)
