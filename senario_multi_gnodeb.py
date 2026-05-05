import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle


DEFAULT_SLICES = [
    {"type": "eMBB", "count": 2},
    {"type": "URLLC", "count": 1},
]


def make_scenario(
    n_gnbs,
    gnb_positions,
    coverage_radius,
    carrier_ids,
    max_prbs_per_gnb,
    n_ues,
    ue_distribution,
    slices=None,
    degradation_zones=None,
    mobility_backend="synthetic",
    sumo_config_path=None,
    sumo_binary="sumo",
    sumo_auto_add_ues=True,
    sumo_vehicle_slice_type="eMBB",
    sumo_person_slice_type="URLLC",
):
    return {
        "n_gnbs": n_gnbs,
        "gnb_positions": gnb_positions,
        "coverage_radius": coverage_radius,
        "carrier_ids": carrier_ids,
        "max_prbs_per_gnb": max_prbs_per_gnb,
        "n_ues": n_ues,
        "ue_distribution": ue_distribution,
        "slices": slices if slices is not None else DEFAULT_SLICES,
        "degradation_zones": degradation_zones or [],
        "slice_priorities": {},
        "mobility_backend": mobility_backend,
        "sumo_config_path": sumo_config_path,
        "sumo_binary": sumo_binary,
        "sumo_auto_add_ues": sumo_auto_add_ues,
        "sumo_vehicle_slice_type": sumo_vehicle_slice_type,
        "sumo_person_slice_type": sumo_person_slice_type,
    }


# ============================================================
# Small / focused scenarios
# ============================================================

scenario_3gnb_overlap = make_scenario(
    n_gnbs=3,
    gnb_positions=[(0.0, 0.0), (400.0, 0.0), (200.0, 350.0)],
    coverage_radius=[350.0, 350.0, 350.0],
    carrier_ids=[0, 0, 0],
    max_prbs_per_gnb=[150, 150, 150],
    n_ues=5,
    ue_distribution="clustered",
    slices=[{"type": "eMBB", "count": 2}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 200.0, "y": 120.0, "radius": 80.0, "loss_db": 15.0, "name": "between_gnbs_center"},
        {"x": 300.0, "y": 220.0, "radius": 60.0, "loss_db": 20.0, "name": "upper_overlap_shadow"},
    ],
)


scenario_3gnb_overlap_large = make_scenario(
    n_gnbs=3,
    gnb_positions=[(0.0, 0.0), (1200.0, 0.0), (600.0, 1040.0)],
    coverage_radius=[800.0, 800.0, 800.0],
    carrier_ids=[0, 0, 0],
    max_prbs_per_gnb=[150, 150, 150],
    n_ues=5,
    ue_distribution="clustered",
    slices=[{"type": "eMBB", "count": 2}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 600.0, "y": 350.0, "radius": 180.0, "loss_db": 15.0, "name": "middle_overlap_shadow"},
        {"x": 900.0, "y": 520.0, "radius": 150.0, "loss_db": 20.0, "name": "right_overlap_interference"},
    ],
)


scenario_4gnb_mixed = make_scenario(
    n_gnbs=4,
    gnb_positions=[(0.0, 0.0), (900.0, 0.0), (450.0, 780.0), (1650.0, 250.0)],
    coverage_radius=[700.0, 700.0, 700.0, 650.0],
    carrier_ids=[0, 0, 0, 0],
    max_prbs_per_gnb=[150, 150, 150, 150],
    n_ues=60,
    ue_distribution="clustered",
    slices=[{"type": "eMBB", "count": 2}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 450.0, "y": 300.0, "radius": 150.0, "loss_db": 15.0, "name": "triangle_overlap_shadow"},
        {"x": 1275.0, "y": 125.0, "radius": 140.0, "loss_db": 18.0, "name": "right_link_interference"},
        {"x": 800.0, "y": 500.0, "radius": 110.0, "loss_db": 20.0, "name": "middle_edge_shadow"},
    ],
)


scenario_7gnb_hex_overlap = make_scenario(
    n_gnbs=7,
    gnb_positions=[
        (0.0, 0.0),
        (520.0, 0.0),
        (260.0, 450.0),
        (-260.0, 450.0),
        (-520.0, 0.0),
        (-260.0, -450.0),
        (260.0, -450.0),
    ],
    coverage_radius=[420.0] * 7,
    carrier_ids=[0] * 7,
    max_prbs_per_gnb=[150] * 7,
    n_ues=105,
    ue_distribution="clustered",
    slices=[{"type": "eMBB", "count": 3}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 260.0, "y": 225.0, "radius": 90.0, "loss_db": 18.0, "name": "between_center_ne"},
        {"x": -260.0, "y": 225.0, "radius": 90.0, "loss_db": 18.0, "name": "between_center_nw"},
        {"x": 0.0, "y": -225.0, "radius": 95.0, "loss_db": 20.0, "name": "between_south_cells"},
    ],
)


scenario_9gnb_dense_overlap = make_scenario(
    n_gnbs=9,
    gnb_positions=[
        (0.0, 0.0), (450.0, 0.0), (900.0, 0.0),
        (0.0, 390.0), (450.0, 390.0), (900.0, 390.0),
        (0.0, 780.0), (450.0, 780.0), (900.0, 780.0),
    ],
    coverage_radius=[340.0] * 9,
    carrier_ids=[0] * 9,
    max_prbs_per_gnb=[150, 120, 150, 120, 180, 120, 150, 120, 150],
    n_ues=135,
    ue_distribution="hotspot",
    slices=[{"type": "eMBB", "count": 4}, {"type": "URLLC", "count": 2}],
    degradation_zones=[
        {"x": 225.0, "y": 195.0, "radius": 85.0, "loss_db": 16.0, "name": "between_cells_1"},
        {"x": 675.0, "y": 195.0, "radius": 85.0, "loss_db": 20.0, "name": "between_cells_2"},
        {"x": 225.0, "y": 585.0, "radius": 85.0, "loss_db": 18.0, "name": "between_cells_3"},
        {"x": 675.0, "y": 585.0, "radius": 85.0, "loss_db": 22.0, "name": "between_cells_4"},
    ],
)


scenario_sumo_3gnb_urban = make_scenario(
    n_gnbs=3,
    gnb_positions=[(0.0, 0.0), (400.0, 0.0), (200.0, 350.0)],
    coverage_radius=[350.0, 350.0, 350.0],
    carrier_ids=[0, 0, 0],
    max_prbs_per_gnb=[150, 150, 150],
    n_ues=20,
    ue_distribution="sumo",
    slices=[{"type": "eMBB", "count": 2}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 200.0, "y": 120.0, "radius": 80.0, "loss_db": 15.0, "name": "between_gnbs_center"},
        {"x": 300.0, "y": 220.0, "radius": 60.0, "loss_db": 20.0, "name": "upper_overlap_shadow"},
    ],
    mobility_backend="sumo",
    sumo_config_path="scenario/mobility/sim.sumocfg",
    sumo_auto_add_ues=False,
    sumo_vehicle_slice_type="eMBB",
    sumo_person_slice_type="URLLC",
)


scenario_sumo_7gnb_hex_urban = make_scenario(
    n_gnbs=7,
    gnb_positions=[
        (0.0, 0.0),
        (520.0, 0.0),
        (260.0, 450.0),
        (-260.0, 450.0),
        (-520.0, 0.0),
        (-260.0, -450.0),
        (260.0, -450.0),
    ],
    coverage_radius=[420.0] * 7,
    carrier_ids=[0] * 7,
    max_prbs_per_gnb=[150] * 7,
    n_ues=20,
    ue_distribution="sumo",
    slices=[{"type": "eMBB", "count": 3}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 260.0, "y": 225.0, "radius": 90.0, "loss_db": 18.0, "name": "between_center_ne"},
        {"x": -260.0, "y": 225.0, "radius": 90.0, "loss_db": 18.0, "name": "between_center_nw"},
        {"x": 0.0, "y": -225.0, "radius": 95.0, "loss_db": 20.0, "name": "between_south_cells"},
    ],
    mobility_backend="sumo",
    sumo_config_path="scenario/mobility/sim.sumocfg",
    sumo_auto_add_ues=False,
    sumo_vehicle_slice_type="eMBB",
    sumo_person_slice_type="URLLC",
)


scenario_sumo_city_corner = make_scenario(
    n_gnbs=4,
    gnb_positions=[
        (100.0, 100.0),
        (500.0, 100.0),
        (100.0, 500.0),
        (500.0, 500.0),
    ],
    coverage_radius=[330.0, 330.0, 330.0, 330.0],
    carrier_ids=[0, 0, 0, 0],
    max_prbs_per_gnb=[150, 150, 150, 150],
    n_ues=20,
    ue_distribution="sumo_city_corner",
    slices=[{"type": "eMBB", "count": 3}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 300.0, "y": 300.0, "radius": 85.0, "loss_db": 14.0, "name": "central_intersection_shadow"},
        {"x": 200.0, "y": 400.0, "radius": 70.0, "loss_db": 18.0, "name": "northwest_corner_blockage"},
        {"x": 430.0, "y": 210.0, "radius": 65.0, "loss_db": 16.0, "name": "east_avenue_interference"},
    ],
    mobility_backend="sumo",
    sumo_config_path="scenario/mobility/sim.sumocfg",
    sumo_auto_add_ues=False,
    sumo_vehicle_slice_type="eMBB",
    sumo_person_slice_type="URLLC",
)


scenario_12gnb_two_ring = make_scenario(
    n_gnbs=12,
    gnb_positions=[
        (0.0, 0.0), (500.0, 0.0), (1000.0, 0.0), (1500.0, 0.0),
        (250.0, 430.0), (750.0, 430.0), (1250.0, 430.0), (1750.0, 430.0),
        (0.0, 860.0), (500.0, 860.0), (1000.0, 860.0), (1500.0, 860.0),
    ],
    coverage_radius=[360.0] * 12,
    carrier_ids=[0] * 12,
    max_prbs_per_gnb=[150] * 12,
    n_ues=180,
    ue_distribution="clustered",
    slices=[{"type": "eMBB", "count": 5}, {"type": "URLLC", "count": 2}],
    degradation_zones=[
        {"x": 250.0, "y": 215.0, "radius": 90.0, "loss_db": 15.0, "name": "between_lower_left"},
        {"x": 750.0, "y": 215.0, "radius": 95.0, "loss_db": 20.0, "name": "between_lower_mid"},
        {"x": 1250.0, "y": 215.0, "radius": 90.0, "loss_db": 18.0, "name": "between_lower_right"},
        {"x": 500.0, "y": 645.0, "radius": 90.0, "loss_db": 16.0, "name": "between_upper_left"},
        {"x": 1000.0, "y": 645.0, "radius": 95.0, "loss_db": 22.0, "name": "between_upper_mid"},
        {"x": 1500.0, "y": 645.0, "radius": 90.0, "loss_db": 18.0, "name": "between_upper_right"},
    ],
)


scenario_worker_12gnb_map_sweep = make_scenario(
    n_gnbs=12,
    gnb_positions=[
        (0.0, 0.0), (500.0, 0.0), (1000.0, 0.0), (1500.0, 0.0),
        (250.0, 430.0), (750.0, 430.0), (1250.0, 430.0), (1750.0, 430.0),
        (0.0, 860.0), (500.0, 860.0), (1000.0, 860.0), (1500.0, 860.0),
    ],
    coverage_radius=[380.0, 350.0, 370.0, 350.0, 390.0, 360.0, 390.0, 360.0, 380.0, 350.0, 370.0, 350.0],
    carrier_ids=[0] * 12,
    max_prbs_per_gnb=[180, 120, 150, 180, 110, 160, 110, 160, 180, 120, 150, 180],
    n_ues=192,
    ue_distribution="map_sweep",
    slices=[{"type": "eMBB", "count": 5}, {"type": "URLLC", "count": 3}],
    degradation_zones=[
        {"x": 250.0, "y": 215.0, "radius": 95.0, "loss_db": 15.0, "name": "lower_left_boundary"},
        {"x": 750.0, "y": 215.0, "radius": 105.0, "loss_db": 20.0, "name": "lower_mid_boundary"},
        {"x": 1250.0, "y": 215.0, "radius": 95.0, "loss_db": 18.0, "name": "lower_right_boundary"},
        {"x": 500.0, "y": 645.0, "radius": 95.0, "loss_db": 16.0, "name": "upper_left_boundary"},
        {"x": 1000.0, "y": 645.0, "radius": 105.0, "loss_db": 22.0, "name": "upper_mid_boundary"},
        {"x": 1500.0, "y": 645.0, "radius": 95.0, "loss_db": 18.0, "name": "upper_right_boundary"},
    ],
)


scenario_worker_16gnb_full_coverage = make_scenario(
    n_gnbs=16,
    gnb_positions=[
        (0.0, 0.0), (420.0, 0.0), (840.0, 0.0), (1260.0, 0.0),
        (0.0, 365.0), (420.0, 365.0), (840.0, 365.0), (1260.0, 365.0),
        (0.0, 730.0), (420.0, 730.0), (840.0, 730.0), (1260.0, 730.0),
        (0.0, 1095.0), (420.0, 1095.0), (840.0, 1095.0), (1260.0, 1095.0),
    ],
    coverage_radius=[
        335.0, 355.0, 355.0, 335.0,
        355.0, 380.0, 380.0, 355.0,
        355.0, 380.0, 380.0, 355.0,
        335.0, 355.0, 355.0, 335.0,
    ],
    carrier_ids=[0] * 16,
    max_prbs_per_gnb=[
        180, 130, 130, 180,
        135, 95, 110, 135,
        135, 110, 95, 135,
        180, 130, 130, 180,
    ],
    n_ues=256,
    ue_distribution="map_sweep",
    slices=[{"type": "eMBB", "count": 6}, {"type": "URLLC", "count": 3}],
    degradation_zones=[
        {"x": 210.0, "y": 182.5, "radius": 85.0, "loss_db": 16.0, "name": "southwest_cross"},
        {"x": 630.0, "y": 182.5, "radius": 95.0, "loss_db": 20.0, "name": "south_mid_cross"},
        {"x": 1050.0, "y": 182.5, "radius": 85.0, "loss_db": 16.0, "name": "southeast_cross"},
        {"x": 210.0, "y": 547.5, "radius": 95.0, "loss_db": 18.0, "name": "west_mid_cross"},
        {"x": 630.0, "y": 547.5, "radius": 110.0, "loss_db": 24.0, "name": "central_blockage_a"},
        {"x": 1050.0, "y": 547.5, "radius": 95.0, "loss_db": 18.0, "name": "east_mid_cross"},
        {"x": 210.0, "y": 912.5, "radius": 85.0, "loss_db": 16.0, "name": "northwest_cross"},
        {"x": 630.0, "y": 912.5, "radius": 110.0, "loss_db": 24.0, "name": "central_blockage_b"},
        {"x": 1050.0, "y": 912.5, "radius": 85.0, "loss_db": 16.0, "name": "northeast_cross"},
    ],
)


# ============================================================
# Larger grid scenarios
# ============================================================

scenario_1 = make_scenario(
    n_gnbs=20,
    gnb_positions=[
        (0.0, 0.0), (300.0, 0.0), (600.0, 0.0), (900.0, 0.0), (1200.0, 0.0),
        (0.0, 300.0), (300.0, 300.0), (600.0, 300.0), (900.0, 300.0), (1200.0, 300.0),
        (0.0, 600.0), (300.0, 600.0), (600.0, 600.0), (900.0, 600.0), (1200.0, 600.0),
        (0.0, 900.0), (300.0, 900.0), (600.0, 900.0), (900.0, 900.0), (1200.0, 900.0),
    ],
    coverage_radius=[250.0] * 20,
    carrier_ids=[
        0, 1, 0, 1, 0,
        1, 0, 1, 0, 1,
        0, 1, 0, 1, 0,
        1, 0, 1, 0, 1,
    ],
    max_prbs_per_gnb=[150] * 20,
    n_ues=400,
    ue_distribution="clustered",
    slices=[{"type": "eMBB", "count": 4}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 150.0, "y": 150.0, "radius": 45.0, "loss_db": 12.0, "name": "small_shadow_A"},
        {"x": 450.0, "y": 150.0, "radius": 80.0, "loss_db": 18.0, "name": "medium_shadow_B"},
        {"x": 750.0, "y": 150.0, "radius": 55.0, "loss_db": 14.0, "name": "small_shadow_C"},
        {"x": 1050.0, "y": 150.0, "radius": 95.0, "loss_db": 22.0, "name": "large_interference_D"},
        {"x": 150.0, "y": 450.0, "radius": 70.0, "loss_db": 16.0, "name": "medium_shadow_E"},
        {"x": 450.0, "y": 450.0, "radius": 110.0, "loss_db": 24.0, "name": "large_blockage_F"},
        {"x": 750.0, "y": 450.0, "radius": 60.0, "loss_db": 15.0, "name": "small_interference_G"},
        {"x": 1050.0, "y": 450.0, "radius": 85.0, "loss_db": 19.0, "name": "medium_blockage_H"},
        {"x": 150.0, "y": 750.0, "radius": 50.0, "loss_db": 13.0, "name": "small_shadow_I"},
        {"x": 450.0, "y": 750.0, "radius": 90.0, "loss_db": 20.0, "name": "large_shadow_J"},
        {"x": 750.0, "y": 750.0, "radius": 75.0, "loss_db": 17.0, "name": "medium_interference_K"},
        {"x": 1050.0, "y": 750.0, "radius": 115.0, "loss_db": 25.0, "name": "large_blockage_L"},
    ],
)


scenario_2 = make_scenario(
    n_gnbs=25,
    gnb_positions=[
        (0.0, 0.0), (250.0, 0.0), (500.0, 0.0), (750.0, 0.0), (1000.0, 0.0),
        (0.0, 250.0), (250.0, 250.0), (500.0, 250.0), (750.0, 250.0), (1000.0, 250.0),
        (0.0, 500.0), (250.0, 500.0), (500.0, 500.0), (750.0, 500.0), (1000.0, 500.0),
        (0.0, 750.0), (250.0, 750.0), (500.0, 750.0), (750.0, 750.0), (1000.0, 750.0),
        (0.0, 1000.0), (250.0, 1000.0), (500.0, 1000.0), (750.0, 1000.0), (1000.0, 1000.0),
    ],
    coverage_radius=[220.0] * 25,
    carrier_ids=[
        0, 1, 2, 0, 1,
        1, 2, 0, 1, 2,
        2, 0, 1, 2, 0,
        0, 1, 2, 0, 1,
        1, 2, 0, 1, 2,
    ],
    max_prbs_per_gnb=[150] * 25,
    n_ues=600,
    ue_distribution="hotspot",
    slices=[{"type": "eMBB", "count": 5}, {"type": "URLLC", "count": 2}],
    degradation_zones=[
        {"x": 125.0, "y": 125.0, "radius": 40.0, "loss_db": 12.0, "name": "tiny_shadow_A"},
        {"x": 375.0, "y": 125.0, "radius": 65.0, "loss_db": 16.0, "name": "medium_shadow_B"},
        {"x": 625.0, "y": 125.0, "radius": 90.0, "loss_db": 22.0, "name": "large_interference_C"},
        {"x": 875.0, "y": 125.0, "radius": 55.0, "loss_db": 15.0, "name": "small_shadow_D"},
        {"x": 125.0, "y": 375.0, "radius": 75.0, "loss_db": 18.0, "name": "medium_blockage_E"},
        {"x": 375.0, "y": 375.0, "radius": 105.0, "loss_db": 25.0, "name": "large_blockage_F"},
        {"x": 625.0, "y": 375.0, "radius": 50.0, "loss_db": 13.0, "name": "small_shadow_G"},
        {"x": 875.0, "y": 375.0, "radius": 80.0, "loss_db": 20.0, "name": "medium_interference_H"},
        {"x": 125.0, "y": 625.0, "radius": 45.0, "loss_db": 12.0, "name": "tiny_shadow_I"},
        {"x": 375.0, "y": 625.0, "radius": 85.0, "loss_db": 19.0, "name": "medium_shadow_J"},
        {"x": 625.0, "y": 625.0, "radius": 115.0, "loss_db": 26.0, "name": "large_hotspot_K"},
        {"x": 875.0, "y": 625.0, "radius": 60.0, "loss_db": 16.0, "name": "small_blockage_L"},
        {"x": 125.0, "y": 875.0, "radius": 70.0, "loss_db": 17.0, "name": "medium_shadow_M"},
        {"x": 375.0, "y": 875.0, "radius": 50.0, "loss_db": 14.0, "name": "small_shadow_N"},
        {"x": 625.0, "y": 875.0, "radius": 95.0, "loss_db": 21.0, "name": "large_shadow_O"},
        {"x": 875.0, "y": 875.0, "radius": 75.0, "loss_db": 18.0, "name": "medium_interference_P"},
    ],
)


scenario_3 = make_scenario(
    n_gnbs=20,
    gnb_positions=[
        (0.0, 0.0), (300.0, 0.0), (600.0, 0.0), (900.0, 0.0), (1200.0, 0.0),
        (0.0, 300.0), (300.0, 300.0), (600.0, 300.0), (900.0, 300.0), (1200.0, 300.0),
        (0.0, 600.0), (300.0, 600.0), (600.0, 600.0), (900.0, 600.0), (1200.0, 600.0),
        (0.0, 900.0), (300.0, 900.0), (600.0, 900.0), (900.0, 900.0), (1200.0, 900.0),
    ],
    coverage_radius=[
        260.0, 240.0, 240.0, 260.0, 240.0,
        240.0, 220.0, 220.0, 240.0, 220.0,
        240.0, 220.0, 260.0, 240.0, 220.0,
        260.0, 240.0, 240.0, 260.0, 240.0,
    ],
    carrier_ids=[
        0, 1, 0, 1, 0,
        1, 0, 1, 0, 1,
        0, 1, 0, 1, 0,
        1, 0, 1, 0, 1,
    ],
    max_prbs_per_gnb=[
        200, 150, 150, 200, 150,
        150, 100, 100, 150, 100,
        150, 100, 200, 150, 100,
        200, 150, 150, 200, 150,
    ],
    n_ues=500,
    ue_distribution="clustered",
    slices=[{"type": "eMBB", "count": 4}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 150.0, "y": 150.0, "radius": 50.0, "loss_db": 13.0, "name": "var_shadow_A"},
        {"x": 450.0, "y": 150.0, "radius": 75.0, "loss_db": 17.0, "name": "var_shadow_B"},
        {"x": 750.0, "y": 150.0, "radius": 100.0, "loss_db": 23.0, "name": "var_blockage_C"},
        {"x": 1050.0, "y": 150.0, "radius": 60.0, "loss_db": 15.0, "name": "var_shadow_D"},
        {"x": 150.0, "y": 450.0, "radius": 90.0, "loss_db": 21.0, "name": "var_interference_E"},
        {"x": 450.0, "y": 450.0, "radius": 55.0, "loss_db": 14.0, "name": "var_shadow_F"},
        {"x": 750.0, "y": 450.0, "radius": 120.0, "loss_db": 26.0, "name": "var_heavy_G"},
        {"x": 1050.0, "y": 450.0, "radius": 70.0, "loss_db": 18.0, "name": "var_shadow_H"},
        {"x": 150.0, "y": 750.0, "radius": 65.0, "loss_db": 16.0, "name": "var_shadow_I"},
        {"x": 450.0, "y": 750.0, "radius": 105.0, "loss_db": 24.0, "name": "var_blockage_J"},
        {"x": 750.0, "y": 750.0, "radius": 80.0, "loss_db": 19.0, "name": "var_interference_K"},
        {"x": 1050.0, "y": 750.0, "radius": 45.0, "loss_db": 12.0, "name": "var_tiny_L"},
    ],
)


scenario_dense_20 = make_scenario(
    n_gnbs=20,
    gnb_positions=[
        (0.0, 0.0), (300.0, 0.0), (600.0, 0.0), (900.0, 0.0), (1200.0, 0.0),
        (0.0, 300.0), (300.0, 300.0), (600.0, 300.0), (900.0, 300.0), (1200.0, 300.0),
        (0.0, 600.0), (300.0, 600.0), (600.0, 600.0), (900.0, 600.0), (1200.0, 600.0),
        (0.0, 900.0), (300.0, 900.0), (600.0, 900.0), (900.0, 900.0), (1200.0, 900.0),
    ],
    coverage_radius=[250.0] * 20,
    carrier_ids=[
        0, 1, 0, 1, 0,
        1, 0, 1, 0, 1,
        0, 1, 0, 1, 0,
        1, 0, 1, 0, 1,
    ],
    max_prbs_per_gnb=[150] * 20,
    n_ues=400,
    ue_distribution="hotspot",
    slices=[{"type": "eMBB", "count": 4}, {"type": "URLLC", "count": 1}],
    degradation_zones=[
        {"x": 150.0, "y": 150.0, "radius": 55.0, "loss_db": 14.0, "name": "dense_shadow_A"},
        {"x": 450.0, "y": 150.0, "radius": 100.0, "loss_db": 24.0, "name": "dense_heavy_B"},
        {"x": 750.0, "y": 150.0, "radius": 70.0, "loss_db": 18.0, "name": "dense_medium_C"},
        {"x": 1050.0, "y": 150.0, "radius": 45.0, "loss_db": 12.0, "name": "dense_tiny_D"},
        {"x": 150.0, "y": 450.0, "radius": 85.0, "loss_db": 20.0, "name": "dense_interference_E"},
        {"x": 450.0, "y": 450.0, "radius": 60.0, "loss_db": 15.0, "name": "dense_shadow_F"},
        {"x": 750.0, "y": 450.0, "radius": 125.0, "loss_db": 28.0, "name": "dense_hotspot_G"},
        {"x": 1050.0, "y": 450.0, "radius": 75.0, "loss_db": 18.0, "name": "dense_medium_H"},
        {"x": 150.0, "y": 750.0, "radius": 65.0, "loss_db": 16.0, "name": "dense_shadow_I"},
        {"x": 450.0, "y": 750.0, "radius": 115.0, "loss_db": 26.0, "name": "dense_blockage_J"},
        {"x": 750.0, "y": 750.0, "radius": 90.0, "loss_db": 21.0, "name": "dense_interference_K"},
        {"x": 1050.0, "y": 750.0, "radius": 50.0, "loss_db": 13.0, "name": "dense_tiny_L"},
    ],
)


scenarios = {
    "scenario_3gnb_overlap": scenario_3gnb_overlap,
    "scenario_3gnb_overlap_large": scenario_3gnb_overlap_large,
    "scenario_4gnb_mixed": scenario_4gnb_mixed,
    "scenario_7gnb_hex_overlap": scenario_7gnb_hex_overlap,
    "scenario_9gnb_dense_overlap": scenario_9gnb_dense_overlap,
    "scenario_sumo_3gnb_urban": scenario_sumo_3gnb_urban,
    "scenario_sumo_7gnb_hex_urban": scenario_sumo_7gnb_hex_urban,
    "scenario_sumo_city_corner": scenario_sumo_city_corner,
    "scenario_12gnb_two_ring": scenario_12gnb_two_ring,
    "scenario_worker_12gnb_map_sweep": scenario_worker_12gnb_map_sweep,
    "scenario_worker_16gnb_full_coverage": scenario_worker_16gnb_full_coverage,
    "scenario_1": scenario_1,
    "scenario_2": scenario_2,
    "scenario_3": scenario_3,
    "scenario_dense_20": scenario_dense_20,
}


def hexagon_vertices(x, y, radius):
    return [
        (
            x + radius * math.cos(math.radians(60 * i)),
            y + radius * math.sin(math.radians(60 * i)),
        )
        for i in range(6)
    ]


def format_slices(slices):
    return ", ".join(f"{s['type']}:{s['count']}" for s in slices)


def validate_degradation_zones(
    scenario,
    min_distance_to_gnb_factor=0.18,
    allow_zone_overlap=False,
):
    warnings = []

    positions = scenario["gnb_positions"]
    radii = scenario["coverage_radius"]
    zones = scenario.get("degradation_zones", [])

    for zi, zone in enumerate(zones):
        zx = float(zone["x"])
        zy = float(zone["y"])
        zr = float(zone["radius"])
        zname = zone.get("name", f"zone_{zi}")

        for gi, ((gx, gy), gr) in enumerate(zip(positions, radii)):
            distance = math.hypot(zx - gx, zy - gy)
            min_allowed = max(zr * 0.75, float(gr) * min_distance_to_gnb_factor)

            if distance < min_allowed:
                warnings.append(
                    f"Zone '{zname}' is close to gNB {gi}: "
                    f"distance={distance:.1f}, recommended_min={min_allowed:.1f}"
                )

        if not allow_zone_overlap:
            for zj in range(zi + 1, len(zones)):
                other = zones[zj]
                ox = float(other["x"])
                oy = float(other["y"])
                oradius = float(other["radius"])
                oname = other.get("name", f"zone_{zj}")

                distance = math.hypot(zx - ox, zy - oy)
                min_allowed = zr + oradius

                if distance < min_allowed:
                    warnings.append(
                        f"Zone '{zname}' overlaps zone '{oname}': "
                        f"distance={distance:.1f}, required={min_allowed:.1f}"
                    )

    return warnings


def plot_scenario_hex(name, scenario, save_dir="scenario_maps_hex", show=False):
    positions = scenario["gnb_positions"]
    radii = scenario["coverage_radius"]
    carriers = scenario["carrier_ids"]
    prbs = scenario["max_prbs_per_gnb"]
    slices = scenario.get("slices", [])
    degradation_zones = scenario.get("degradation_zones", [])

    fig, ax = plt.subplots(figsize=(12, 9))

    all_x = []
    all_y = []

    for idx, ((x, y), radius, carrier_id, prb_count) in enumerate(
        zip(positions, radii, carriers, prbs)
    ):
        verts = hexagon_vertices(x, y, radius)

        polygon = Polygon(
            verts,
            closed=True,
            fill=False,
            linewidth=1.2,
            alpha=0.7,
        )
        ax.add_patch(polygon)

        ax.scatter([x], [y], s=35)

        ax.text(
            x + 8,
            y + 8,
            f"gNB {idx}\nC{carrier_id}\n{prb_count} PRB",
            fontsize=7,
        )

        all_x.extend(v[0] for v in verts)
        all_y.extend(v[1] for v in verts)

    for zone in degradation_zones:
        zx = float(zone["x"])
        zy = float(zone["y"])
        zr = float(zone["radius"])
        loss_db = float(zone.get("loss_db", 0.0))
        zone_name = zone.get("name", "zone")

        circle_fill = Circle(
            (zx, zy),
            zr,
            fill=True,
            alpha=0.14,
            linewidth=0,
        )
        ax.add_patch(circle_fill)

        circle_border = Circle(
            (zx, zy),
            zr,
            fill=False,
            linestyle="--",
            linewidth=2.0,
            alpha=0.9,
        )
        ax.add_patch(circle_border)

        ax.scatter([zx], [zy], s=35, marker="x")

        ax.text(
            zx + 8,
            zy + 8,
            f"{zone_name}\n-{loss_db:.0f} dB\nr={zr:.0f}",
            fontsize=8,
        )

        all_x.extend([zx - zr, zx + zr])
        all_y.extend([zy - zr, zy + zr])

    margin = 100

    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)

    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")

    ax.set_title(
        f"{name}\n"
        f"gNBs={scenario['n_gnbs']} | "
        f"UEs={scenario['n_ues']} | "
        f"distribution={scenario['ue_distribution']} | "
        f"slices={format_slices(slices)} | "
        f"degradation zones={len(degradation_zones)}"
    )

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    output_path = save_path / f"{name}_hex.png"

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return output_path


if __name__ == "__main__":
    print("Available scenarios:")

    for name, scenario_cfg in scenarios.items():
        warnings = validate_degradation_zones(
            scenario_cfg,
            min_distance_to_gnb_factor=0.18,
            allow_zone_overlap=False,
        )

        print(
            f" - {name}: "
            f"gNBs={scenario_cfg['n_gnbs']}, "
            f"UEs={scenario_cfg['n_ues']}, "
            f"slices={format_slices(scenario_cfg['slices'])}, "
            f"degradation_zones={len(scenario_cfg.get('degradation_zones', []))}, "
            f"warnings={len(warnings)}"
        )

        for warning in warnings:
            print(f"   WARNING: {warning}")

    print("\nGenerating hex plots...")

    for scenario_name, scenario_cfg in scenarios.items():
        output = plot_scenario_hex(
            scenario_name,
            scenario_cfg,
            save_dir="scenario_maps_hex",
            show=False,
        )

        print(f"Saved: {output}")
