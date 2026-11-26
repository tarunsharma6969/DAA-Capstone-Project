"""
Generates the three benchmark datasets in datasets/:
- datasets/small_dataset.json  (Gurugram / NCR realistic dispatch network, 11 nodes, 15 parcels)
- datasets/medium_dataset.json (Synthetic regional network, 35 nodes, 75 parcels)
- datasets/large_dataset.json  (Synthetic metropolitan network, 180 nodes, 450 parcels)
"""

import math
import os
from core.domain import DispatchScenario, Parcel
from core.io_manager import generate_synthetic_scenario, save_scenario_json
from core.network import RoadNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "datasets")


def create_gurugram_small_scenario() -> DispatchScenario:
    hubs = [
        (0, "KRMU Sohna Rd Hub", 10.0, 2.0),
        (1, "Badshahpur Chowk", 12.5, 6.0),
        (2, "Subhash Chowk", 14.0, 9.5),
        (3, "Rajiv Chowk", 13.5, 13.5),
        (4, "Sector 56 Market", 20.0, 10.0),
        (5, "HUDA City Centre", 16.5, 15.5),
        (6, "Sector 14", 11.0, 17.5),
        (7, "IFFCO Chowk", 18.0, 18.5),
        (8, "DLF Cyber City", 23.5, 17.0),
        (9, "Udyog Vihar Ph-4", 21.5, 22.0),
        (10, "Sector 29 Leisure Valley", 15.0, 20.5),
    ]
    net = RoadNetwork()
    coords = {}
    for nid, name, x, y in hubs:
        net.register_node(nid, name, x, y)
        coords[nid] = (x, y)

    corridors = [
        (0, 1), (1, 2), (2, 3), (2, 4), (3, 5), (3, 6), (4, 5), (4, 8),
        (5, 7), (5, 10), (6, 10), (7, 8), (7, 9), (8, 9), (9, 10),
    ]
    for u, v in corridors:
        km = round(math.dist(coords[u], coords[v]) * 1.22, 1)
        net.connect_nodes(u, v, km)
    net.connect_nodes(1, 6, 13.5)

    manifest = [
        ("P01", 5, 8, 55, 2.0, 5),
        ("P02", 8, 10, 60, 2.5, 5),
        ("P03", 7, 5, 45, 3.0, 4),
        ("P04", 10, 7, 42, 3.5, 4),
        ("P05", 3, 11, 38, 4.0, 3),
        ("P06", 2, 4, 28, 4.5, 3),
        ("P07", 9, 6, 50, 3.5, 4),
        ("P08", 1, 6, 22, 5.5, 2),
        ("P09", 6, 9, 32, 6.5, 3),
        ("P10", 4, 12, 36, 7.0, 2),
        ("P11", 7, 4, 24, 6.0, 3),
        ("P12", 5, 14, 40, 8.5, 2),
        ("P13", 9, 8, 46, 5.0, 4),
        ("P14", 3, 5, 18, 10.0, 1),
        ("P15", 4, 55, 15, 18.0, 1),  # Oversized parcel edge-case (> 40 kg capacity)
    ]
    parcels = [Parcel(*row) for row in manifest]
    return DispatchScenario(
        scenario_name="gurugram_hub_small",
        network=net,
        parcels=parcels,
        depot_node=0,
        vehicle_capacity_kg=40,
        avg_speed_kmph=32.0,
        drop_service_mins=5.0,
        hub_reload_mins=10.0,
    )


def build_all_datasets() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    save_scenario_json(create_gurugram_small_scenario(), os.path.join(DATA_DIR, "small_dataset.json"))
    save_scenario_json(
        generate_synthetic_scenario("ncr_medium_grid", num_nodes=35, num_parcels=75, capacity_kg=60, seed=42),
        os.path.join(DATA_DIR, "medium_dataset.json"),
    )
    save_scenario_json(
        generate_synthetic_scenario("metro_large_grid", num_nodes=180, num_parcels=450, capacity_kg=100, seed=99),
        os.path.join(DATA_DIR, "large_dataset.json"),
    )


if __name__ == "__main__":
    build_all_datasets()
    print("Generated small, medium, and large datasets in:", DATA_DIR)
