"""
Dataset Serialization, Validation & Synthetic Scenario Generator (Phase 1 & Phase 4)
"""

import json
import math
import random
from typing import List
from .domain import DispatchScenario, Parcel
from .network import RoadNetwork


class ScenarioValidationError(ValueError):
    pass


def load_scenario_json(filepath: str) -> DispatchScenario:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError as exc:
        raise ScenarioValidationError(f"Scenario file not found: {filepath}") from exc
    except json.JSONDecodeError as exc:
        raise ScenarioValidationError(f"Malformed JSON in {filepath}: {exc}") from exc

    try:
        net = RoadNetwork()
        for node in raw["nodes"]:
            net.register_node(int(node["id"]), node.get("name"), node.get("x"), node.get("y"))
        for u, v, km in raw["edges"]:
            if int(u) not in net.adj or int(v) not in net.adj:
                raise ScenarioValidationError(f"Edge ({u}, {v}) references an undefined node.")
            net.connect_nodes(int(u), int(v), float(km))

        depot = int(raw.get("depot", 0))
        if depot not in net.adj:
            raise ScenarioValidationError("Depot node ID is not registered in the network.")

        parcels: List[Parcel] = []
        seen_ids = set()
        for item in raw["parcels"]:
            p = Parcel(
                parcel_id=str(item["id"]),
                destination=int(item["destination"]),
                weight_kg=int(item["weight"]),
                priority_value=int(item["value"]),
                deadline_hours=float(item["deadline_h"]),
                tier=int(item["priority"]),
            )
            if p.parcel_id in seen_ids:
                raise ScenarioValidationError(f"Duplicate parcel ID detected: {p.parcel_id}")
            seen_ids.add(p.parcel_id)
            if p.destination not in net.adj or p.destination == depot:
                raise ScenarioValidationError(f"Invalid destination {p.destination} for {p.parcel_id}")
            if p.weight_kg <= 0 or p.priority_value <= 0 or p.deadline_hours <= 0:
                raise ScenarioValidationError(f"Non-positive weight/value/deadline on {p.parcel_id}")
            parcels.append(p)

        cap = int(raw.get("capacity_kg", 45))
        if cap <= 0:
            raise ScenarioValidationError("Vehicle capacity must be positive.")

        return DispatchScenario(
            scenario_name=raw.get("name", "courier_scenario"),
            network=net,
            parcels=parcels,
            depot_node=depot,
            vehicle_capacity_kg=cap,
            avg_speed_kmph=float(raw.get("speed_kmph", 32.0)),
            drop_service_mins=float(raw.get("service_minutes", 5.0)),
            hub_reload_mins=float(raw.get("loading_minutes", 10.0)),
        )
    except KeyError as exc:
        raise ScenarioValidationError(f"Missing required JSON key: {exc}") from exc


def save_scenario_json(scenario: DispatchScenario, filepath: str) -> None:
    net = scenario.network
    payload = {
        "name": scenario.scenario_name,
        "depot": scenario.depot_node,
        "capacity_kg": scenario.vehicle_capacity_kg,
        "speed_kmph": scenario.avg_speed_kmph,
        "service_minutes": scenario.drop_service_mins,
        "loading_minutes": scenario.hub_reload_mins,
        "nodes": [
            {
                "id": nid,
                "name": net.node_label(nid),
                "x": net.coordinates.get(nid, (None, None))[0],
                "y": net.coordinates.get(nid, (None, None))[1],
            }
            for nid in net.node_ids
        ],
        "edges": [[u, v, w] for u, v, w in net.edge_list()],
        "parcels": [
            {
                "id": p.parcel_id,
                "destination": p.destination,
                "weight": p.weight_kg,
                "value": p.priority_value,
                "deadline_h": p.deadline_hours,
                "priority": p.tier,
            }
            for p in scenario.parcels
        ],
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def generate_random_network(num_nodes: int, seed: int = 101, plane_km: float = 30.0) -> RoadNetwork:
    """Builds a connected geometric road graph using a random spanning tree + local cross-links."""
    rng = random.Random(seed)
    net = RoadNetwork()
    coords = {}
    for i in range(num_nodes):
        x = round(rng.uniform(1.0, plane_km), 2)
        y = round(rng.uniform(1.0, plane_km), 2)
        label = "Central Hub" if i == 0 else f"Zone-{i}"
        net.register_node(i, label, x, y)
        coords[i] = (x, y)

    connected = [0]
    unconnected = list(range(1, num_nodes))
    rng.shuffle(unconnected)
    for node in unconnected:
        anchor = min(connected, key=lambda c: math.dist(coords[node], coords[c]))
        road_km = round(math.dist(coords[node], coords[anchor]) * rng.uniform(1.1, 1.35), 1)
        net.connect_nodes(node, anchor, max(1.0, road_km))
        connected.append(node)

    for i in range(num_nodes):
        nearest = sorted(
            [j for j in range(num_nodes) if j != i],
            key=lambda j: math.dist(coords[i], coords[j]),
        )[:3]
        for nbr in nearest:
            existing = {v for v, _ in net.adj[i]}
            if nbr not in existing and rng.random() < 0.65:
                road_km = round(math.dist(coords[i], coords[nbr]) * rng.uniform(1.15, 1.4), 1)
                net.connect_nodes(i, nbr, max(1.0, road_km))
    return net


def generate_synthetic_scenario(
    name: str,
    num_nodes: int,
    num_parcels: int,
    capacity_kg: int = 55,
    seed: int = 101,
) -> DispatchScenario:
    rng = random.Random(seed)
    net = generate_random_network(num_nodes, seed=seed)
    parcels = [
        Parcel(
            parcel_id=f"PKG-{i + 1:04d}",
            destination=rng.randint(1, num_nodes - 1),
            weight_kg=rng.randint(2, min(18, max(5, capacity_kg // 3))),
            priority_value=rng.randint(15, 95),
            deadline_hours=round(rng.uniform(1.5, 18.0), 1),
            tier=rng.randint(1, 5),
        )
        for i in range(num_parcels)
    ]
    return DispatchScenario(
        scenario_name=name,
        network=net,
        parcels=parcels,
        depot_node=0,
        vehicle_capacity_kg=capacity_kg,
    )
