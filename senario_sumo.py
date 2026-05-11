#!/usr/bin/env python3
"""Build and load SUMO-backed gNB scenarios from local city_senario OSM maps.

The project has three local maps under city_senario:

- Muncgin_map.osm
- berlin.osm
- deggendorf_map.osm

This module is the single local-city scenario entry point. The historical
Muncgin function/variable names are kept as aliases so existing notebooks keep
working while new code can use the generic city helpers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from prepare_sumo_city import parse_conv_boundary, write_sumocfg


REPO_ROOT = Path(__file__).resolve().parent
CITY_SCENARIO_DIR = REPO_ROOT / "city_senario"
MOBILITY_ROOT = REPO_ROOT / "scenario" / "mobility"
RANDOM_TRIPS = Path(os.environ.get("SUMO_HOME", "/usr/share/sumo")) / "tools" / "randomTrips.py"

LOCAL_CITY_MAPS = {
    "muncgin_city": {
        "osm_path": CITY_SCENARIO_DIR / "Muncgin_map.osm",
        "scenario_name": "scenario_sumo_muncgin_city",
        "n_gnbs": 36,
        "coverage_radius": 145.0,
    },
    "berlin_city": {
        "osm_path": CITY_SCENARIO_DIR / "berlin.osm",
        "scenario_name": "scenario_sumo_berlin_city",
        "n_gnbs": 36,
        "coverage_radius": 145.0,
    },
    "deggendorf_city": {
        "osm_path": CITY_SCENARIO_DIR / "deggendorf_map.osm",
        "scenario_name": "scenario_sumo_deggendorf_city",
        "n_gnbs": 24,
        "coverage_radius": 145.0,
    },
}

DEFAULT_CITY = "muncgin_city"
DEFAULT_OSM_PATH = LOCAL_CITY_MAPS[DEFAULT_CITY]["osm_path"]
DEFAULT_OUTPUT_DIR = MOBILITY_ROOT / DEFAULT_CITY
DEFAULT_SCENARIO_NAME = LOCAL_CITY_MAPS[DEFAULT_CITY]["scenario_name"]
DEFAULT_MIN_CANDIDATE_GNBS = 3
DEFAULT_MIN_CANDIDATE_COVERAGE_FRACTION = 0.85
DEFAULT_RADIUS_STEP = 5.0

DEFAULT_SLICES = [
    {"type": "eMBB", "count": 3},
    {"type": "URLLC", "count": 1},
]

DEMAND_PROFILES = {
    "midday": {
        "description": "Peak-hour profile: empty start, Poisson ramp, plateau, second surge, decline.",
        "vehicle_speed_factor": 1.35,
        "vehicle_segments": [
            {"begin": 180, "end": 480, "period": 8.0, "binomial": 20},
            {"begin": 480, "end": 900, "period": 3.5, "binomial": 30},
            {"begin": 900, "end": 1200, "period": 3.5, "binomial": 30},
            {"begin": 1200, "end": 1440, "period": 2.2, "binomial": 40},
            {"begin": 1440, "end": 2500, "period": 7.0, "binomial": 20},
        ],
        "person_segments": [
            {"begin": 210, "end": 540, "period": 14.0, "binomial": 20},
            {"begin": 540, "end": 1200, "period": 7.0, "binomial": 25},
            {"begin": 1200, "end": 1440, "period": 5.0, "binomial": 30},
            {"begin": 1440, "end": 2500, "period": 16.0, "binomial": 20},
        ],
    },
    "night": {
        "description": "Night profile: few UEs, decreasing demand, occasional random existence.",
        "vehicle_speed_factor": 0.95,
        "vehicle_segments": [
            {"begin": 0, "end": 300, "period": 18.0, "binomial": 20},
            {"begin": 300, "end": 900, "period": 35.0, "binomial": 20},
            {"begin": 900, "end": 2500, "period": 75.0, "binomial": 15},
        ],
        "person_segments": [
            {"begin": 0, "end": 420, "period": 45.0, "binomial": 15},
            {"begin": 420, "end": 1200, "period": 90.0, "binomial": 10},
            {"begin": 1200, "end": 2500, "period": 180.0, "binomial": 8},
        ],
    },
}

EXTRA_OSM_SUMO_TYPES = {
    "highway.footway": {"speed": "1.39", "allow": "pedestrian", "priority": "1"},
    "highway.path": {"speed": "1.39", "allow": "pedestrian bicycle", "priority": "1"},
    "highway.cycleway": {"speed": "5.56", "allow": "bicycle", "priority": "1"},
    "highway.pedestrian": {"speed": "1.39", "allow": "pedestrian", "priority": "1"},
    "highway.steps": {"speed": "0.80", "allow": "pedestrian", "priority": "1"},
    "railway.rail": {"speed": "27.78", "allow": "rail rail_electric", "priority": "1"},
    "railway.light_rail": {"speed": "13.89", "allow": "rail_urban", "priority": "1"},
    "railway.tram": {"speed": "13.89", "allow": "rail_urban", "priority": "1"},
    "railway.subway": {"speed": "13.89", "allow": "rail_urban", "priority": "1"},
}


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
    demand_profile=None,
    sumo_demand_segments=None,
    sumo_vehicle_speed_factor=None,
):
    scenario = {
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
    if demand_profile is not None:
        scenario["demand_profile"] = demand_profile
    if sumo_demand_segments is not None:
        scenario["sumo_demand_segments"] = sumo_demand_segments
    if sumo_vehicle_speed_factor is not None:
        scenario["sumo_vehicle_speed_factor"] = sumo_vehicle_speed_factor
    return scenario


def repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def city_names() -> list[str]:
    return sorted(LOCAL_CITY_MAPS)


def city_config(city: str) -> dict:
    if city not in LOCAL_CITY_MAPS:
        valid = ", ".join(city_names())
        raise KeyError(f"Unknown city '{city}'. Valid local cities: {valid}")
    return LOCAL_CITY_MAPS[city]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert local city_senario OSM maps into SUMO training scenarios."
    )
    parser.add_argument(
        "--city",
        choices=city_names() + ["all"],
        default=DEFAULT_CITY,
        help="Local city map to prepare, or 'all'.",
    )
    parser.add_argument(
        "--osm-path",
        default=None,
        help="Optional custom local OSM path. Only valid when --city is not all.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory. Defaults to scenario/mobility/<city>.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(DEMAND_PROFILES) + ["all"],
        default="all",
        help="SUMO UE demand profile to prepare. Use 'all' for midday and night.",
    )
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--end", type=int, default=2500)
    parser.add_argument("--step-length", type=float, default=1.0)
    parser.add_argument("--vehicle-period", type=float, default=4.0)
    parser.add_argument("--person-period", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-gnbs",
        type=int,
        default=None,
        help="Override city default gNB count.",
    )
    parser.add_argument(
        "--coverage-radius",
        type=float,
        default=None,
        help=(
            "Override gNB coverage radius in SUMO meters. If omitted, the "
            "radius is auto-tuned from the city default for candidate overlap."
        ),
    )
    parser.add_argument(
        "--min-candidate-gnbs",
        type=int,
        default=DEFAULT_MIN_CANDIDATE_GNBS,
        help="Target minimum overlapping gNBs on sampled road points when auto-tuning radius.",
    )
    parser.add_argument(
        "--min-candidate-coverage-fraction",
        type=float,
        default=DEFAULT_MIN_CANDIDATE_COVERAGE_FRACTION,
        help="Required fraction of sampled road points meeting --min-candidate-gnbs.",
    )
    parser.add_argument(
        "--fixed-ues",
        type=int,
        default=0,
        help="Synthetic fixed UEs to pre-create. Keep 0 to use SUMO vehicles/persons as UEs.",
    )
    parser.add_argument("--prbs-per-gnb", type=int, default=150)
    parser.add_argument(
        "--pedestrians",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate pedestrian SUMO demand. Pedestrians are mapped to URLLC UEs.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def run_command(cmd: list[str], cwd: Path | None = None) -> None:
    print(" ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


def profile_names() -> list[str]:
    return sorted(DEMAND_PROFILES)


def make_boundary_projector(net_path: Path):
    location = ET.parse(net_path).getroot().find("location")
    if location is None:
        raise ValueError(f"Could not read SUMO location metadata from {net_path}")

    lon_min, lat_min, lon_max, lat_max = [
        float(value) for value in location.get("origBoundary").split(",")
    ]
    x_min, y_min, x_max, y_max = [
        float(value) for value in location.get("convBoundary").split(",")
    ]

    def project(lon: float, lat: float) -> tuple[float, float]:
        x_ratio = (lon - lon_min) / max(lon_max - lon_min, 1e-9)
        y_ratio = (lat - lat_min) / max(lat_max - lat_min, 1e-9)
        return x_min + x_ratio * (x_max - x_min), y_min + y_ratio * (y_max - y_min)

    return project


def make_sumo_projector(net_path: Path):
    fallback_projector = make_boundary_projector(net_path)
    try:
        import sumolib

        sumo_net = sumolib.net.readNet(str(net_path))
    except Exception:
        sumo_net = None

    def project(lon: float, lat: float) -> tuple[float, float]:
        if sumo_net is None:
            return fallback_projector(lon, lat)
        try:
            return sumo_net.convertLonLat2XY(lon, lat)
        except ModuleNotFoundError:
            return fallback_projector(lon, lat)

    return project


def append_extra_osm_edges_to_net(osm_path: Path, net_path: Path) -> int:
    """Add filtered OSM-only pedestrian/bicycle/rail geometry to a SUMO net file."""

    net_tree = ET.parse(net_path)
    net_root = net_tree.getroot()
    project = make_sumo_projector(net_path)

    existing_types = {elem.get("id") for elem in net_root.findall("type")}
    insert_at = 0
    for idx, child in enumerate(list(net_root)):
        if child.tag in {"location", "type"}:
            insert_at = idx + 1

    for type_id, attrs in EXTRA_OSM_SUMO_TYPES.items():
        if type_id in existing_types:
            continue
        type_elem = ET.Element(
            "type",
            {
                "id": type_id,
                "priority": attrs["priority"],
                "numLanes": "1",
                "speed": attrs["speed"],
                "allow": attrs["allow"],
            },
        )
        net_root.insert(insert_at, type_elem)
        insert_at += 1

    nodes = {}
    ways = []
    for _, elem in ET.iterparse(osm_path, events=("end",)):
        if elem.tag == "node":
            node_id = elem.get("id")
            lat = elem.get("lat")
            lon = elem.get("lon")
            if node_id and lat and lon:
                nodes[node_id] = (float(lon), float(lat))
        elif elem.tag == "way":
            tags = {tag.get("k"): tag.get("v") for tag in elem.findall("tag")}
            way_type = None
            if tags.get("highway"):
                highway_type = f"highway.{tags['highway']}"
                if highway_type in EXTRA_OSM_SUMO_TYPES:
                    way_type = highway_type
            elif tags.get("railway"):
                railway_type = f"railway.{tags['railway']}"
                if railway_type in EXTRA_OSM_SUMO_TYPES:
                    way_type = railway_type

            if way_type:
                refs = [nd.get("ref") for nd in elem.findall("nd") if nd.get("ref") in nodes]
                if len(refs) >= 2:
                    ways.append((elem.get("id", str(len(ways))), way_type, refs))
            elem.clear()

    existing_junctions = {elem.get("id") for elem in net_root.findall("junction")}
    existing_edges = {elem.get("id") for elem in net_root.findall("edge")}
    added_junctions = set()
    new_junctions = []
    new_edges = []
    added_edges = 0

    def junction_id(node_ref: str) -> str:
        if node_ref in existing_junctions:
            return node_ref
        return f"osm_extra_node_{node_ref}"

    for way_id, way_type, refs in ways:
        points = []
        for ref in refs:
            lon, lat = nodes[ref]
            points.append(project(lon, lat))

        start_ref = refs[0]
        end_ref = refs[-1]
        for ref, (x, y) in ((start_ref, points[0]), (end_ref, points[-1])):
            jid = junction_id(ref)
            if jid in existing_junctions or jid in added_junctions:
                continue
            new_junctions.append(
                ET.Element(
                    "junction",
                    {
                        "id": jid,
                        "type": "dead_end",
                        "x": f"{x:.2f}",
                        "y": f"{y:.2f}",
                        "incLanes": "",
                        "intLanes": "",
                    },
                )
            )
            added_junctions.add(jid)

        edge_id = f"osm_extra:{way_id}"
        if edge_id in existing_edges:
            continue
        shape = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        length = sum(
            math.hypot(x2 - x1, y2 - y1)
            for (x1, y1), (x2, y2) in zip(points, points[1:])
        )
        edge = ET.Element(
            "edge",
            {
                "id": edge_id,
                "from": junction_id(start_ref),
                "to": junction_id(end_ref),
                "priority": EXTRA_OSM_SUMO_TYPES[way_type]["priority"],
                "type": way_type,
            },
        )
        ET.SubElement(
            edge,
            "lane",
            {
                "id": f"{edge_id}_0",
                "index": "0",
                "allow": EXTRA_OSM_SUMO_TYPES[way_type]["allow"],
                "speed": EXTRA_OSM_SUMO_TYPES[way_type]["speed"],
                "length": f"{max(length, 0.10):.2f}",
                "shape": shape,
            },
        )
        existing_edges.add(edge_id)
        new_edges.append(edge)
        added_edges += 1

    children = list(net_root)
    first_junction_idx = next(
        (idx for idx, child in enumerate(children) if child.tag == "junction"),
        len(children),
    )
    for offset, edge in enumerate(new_edges):
        net_root.insert(first_junction_idx + offset, edge)

    children = list(net_root)
    first_connection_idx = next(
        (idx for idx, child in enumerate(children) if child.tag == "connection"),
        len(children),
    )
    for offset, junction in enumerate(new_junctions):
        net_root.insert(first_connection_idx + offset, junction)

    net_tree.write(net_path, encoding="UTF-8", xml_declaration=True)
    return added_edges


def route_departure_time(elem: ET.Element) -> float:
    try:
        return float(elem.get("depart", "0"))
    except ValueError:
        return 0.0


def merge_route_xml_files(
    source_paths: list[Path],
    output_path: Path,
    vehicle_speed_factor: float | None = None,
) -> int:
    root = ET.Element(
        "routes",
        {
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:noNamespaceSchemaLocation": "http://sumo.dlr.de/xsd/routes_file.xsd",
        },
    )
    vtypes: dict[str, ET.Element] = {}
    entities: list[ET.Element] = []

    for source_path in source_paths:
        if not source_path.exists() or source_path.stat().st_size == 0:
            continue
        source_root = ET.parse(source_path).getroot()
        for child in list(source_root):
            if child.tag == "vType":
                child_copy = ET.fromstring(ET.tostring(child, encoding="unicode"))
                if vehicle_speed_factor is not None:
                    child_copy.set("speedFactor", f"{vehicle_speed_factor:.2f}")
                    child_copy.set("sigma", "0.20")
                vtypes.setdefault(child_copy.get("id", "veh_passenger"), child_copy)
            elif child.tag in {"vehicle", "person", "trip"}:
                child_copy = ET.fromstring(ET.tostring(child, encoding="unicode"))
                if child_copy.tag == "vehicle" and vehicle_speed_factor is not None:
                    child_copy.set("departSpeed", "max")
                entities.append(child_copy)

    for vtype in vtypes.values():
        root.append(vtype)

    entities.sort(key=route_departure_time)
    for idx, entity in enumerate(entities):
        prefix = "veh" if entity.tag == "vehicle" else "person" if entity.tag == "person" else "trip"
        entity.set("id", f"{prefix}{idx}")
        root.append(entity)

    tree = ET.ElementTree(root)
    ET.indent(tree, space="    ")
    tree.write(output_path, encoding="UTF-8", xml_declaration=True)
    return len(entities)


def generate_profiled_random_routes(
    net_file: Path,
    output_dir: Path,
    profile_name: str,
    begin: int,
    end: int,
    seed: int,
    pedestrians: bool,
) -> list[str]:
    profile = DEMAND_PROFILES[profile_name]
    route_files: list[str] = []

    def run_segments(entity_name: str, segments: list[dict], is_person: bool, speed_factor: float | None):
        route_path = output_dir / f"{entity_name}.rou.xml"
        trip_path = output_dir / f"{entity_name}.trips.xml"
        if is_person and not pedestrians:
            return 0

        segment_route_paths = []
        segment_trip_paths = []
        with tempfile.TemporaryDirectory(prefix=f"{profile_name}_{entity_name}_") as tmp:
            tmp_dir = Path(tmp)
            for idx, segment in enumerate(segments):
                segment_begin = max(int(segment["begin"]), int(begin))
                segment_end = min(int(segment["end"]), int(end))
                if segment_end <= segment_begin:
                    continue

                seg_route = tmp_dir / f"{entity_name}_{idx}.rou.xml"
                seg_trip = tmp_dir / f"{entity_name}_{idx}.trips.xml"
                cmd = [
                    sys.executable,
                    str(RANDOM_TRIPS),
                    "--net-file",
                    str(net_file),
                    "--route-file",
                    str(seg_route),
                    "--output-trip-file",
                    str(seg_trip),
                    "--begin",
                    str(segment_begin),
                    "--end",
                    str(segment_end),
                    "--period",
                    str(segment["period"]),
                    "--binomial",
                    str(int(segment.get("binomial", 20))),
                    "--seed",
                    str(seed + idx + (1000 if is_person else 0)),
                    "--validate",
                    "--prefix",
                    f"{entity_name}_{profile_name}_{idx}_",
                ]
                if is_person:
                    cmd.append("--pedestrians")
                else:
                    cmd.extend(["--vehicle-class", "passenger"])
                run_command(cmd)
                segment_route_paths.append(seg_route)
                segment_trip_paths.append(seg_trip)

            count = merge_route_xml_files(segment_route_paths, route_path, speed_factor)
            merge_route_xml_files(segment_trip_paths, trip_path, speed_factor)
            return count

    vehicle_count = run_segments(
        "vehicles",
        profile["vehicle_segments"],
        is_person=False,
        speed_factor=float(profile.get("vehicle_speed_factor", 1.0)),
    )
    route_files.append("vehicles.rou.xml")

    person_count = run_segments(
        "persons",
        profile["person_segments"],
        is_person=True,
        speed_factor=None,
    )
    if pedestrians:
        route_files.append("persons.rou.xml")

    print(
        f"Generated {profile_name} demand in {output_dir}: "
        f"vehicles={vehicle_count}, persons={person_count}"
    )
    return route_files


def ensure_local_tools() -> None:
    missing = []
    if shutil.which("netconvert") is None:
        missing.append("netconvert")
    if not RANDOM_TRIPS.exists():
        missing.append(str(RANDOM_TRIPS))
    if missing:
        raise FileNotFoundError(
            "Missing SUMO tools: "
            + ", ".join(missing)
            + ". Install SUMO or set SUMO_HOME to the SUMO installation."
        )


def build_dense_hex_gnb_layout(
    bounds: tuple[float, float, float, float],
    n_gnbs: int,
    prbs_per_gnb: int,
    coverage_radius: float | None = None,
) -> dict:
    x_min, y_min, x_max, y_max = bounds
    width = max(x_max - x_min, 1.0)
    height = max(y_max - y_min, 1.0)

    cols = max(1, round(math.sqrt(n_gnbs * width / max(height, 1.0))))
    rows = math.ceil(n_gnbs / cols)
    while rows * cols < n_gnbs:
        cols += 1
        rows = math.ceil(n_gnbs / cols)

    x_pad = 0.10 * width
    y_pad = 0.10 * height
    usable_width = max(width - 2.0 * x_pad, 1.0)
    usable_height = max(height - 2.0 * y_pad, 1.0)
    x_step = usable_width / max(cols - 0.5, 1.0)
    y_step = usable_height / max(rows - 1, 1)

    positions = []
    for row in range(rows):
        row_offset = 0.5 * x_step if row % 2 else 0.0
        for col in range(cols):
            x = x_min + x_pad + col * x_step + row_offset
            y = y_min + y_pad + row * y_step
            if x > x_max - x_pad:
                continue
            positions.append((x, y))

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    positions = sorted(positions, key=lambda pos: math.hypot(pos[0] - cx, pos[1] - cy))[:n_gnbs]
    positions = sorted(positions, key=lambda pos: (pos[1], pos[0]))

    radius = coverage_radius
    if radius is None:
        radius = 0.68 * max(width, height) / math.sqrt(n_gnbs)

    return {
        "gnb_positions": [[round(x, 3), round(y, 3)] for x, y in positions],
        "coverage_radius": [round(radius, 3)] * len(positions),
        "carrier_ids": [0] * len(positions),
        "max_prbs_per_gnb": [int(prbs_per_gnb)] * len(positions),
    }


def sample_sumo_net_points(net_path: Path, spacing: float = 25.0) -> list[tuple[float, float]]:
    """Sample drivable/pedestrian lane geometry for candidate-overlap checks."""

    points: list[tuple[float, float]] = []
    root = ET.parse(net_path).getroot()

    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        for lane in edge.findall("lane"):
            shape = lane.get("shape")
            if not shape:
                continue

            lane_points = []
            for item in shape.split():
                x, y = item.split(",")[:2]
                lane_points.append((float(x), float(y)))

            if len(lane_points) == 1:
                points.append(lane_points[0])
                continue

            for (x1, y1), (x2, y2) in zip(lane_points, lane_points[1:]):
                segment_length = math.hypot(x2 - x1, y2 - y1)
                samples = max(1, int(segment_length // max(spacing, 1e-6)))
                for idx in range(samples + 1):
                    t = idx / samples
                    points.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))

    return points


def candidate_coverage_fraction(
    positions: list[list[float]] | list[tuple[float, float]],
    points: list[tuple[float, float]],
    radius: float,
    min_candidate_gnbs: int,
) -> float:
    if not points:
        return 1.0

    radius_sq = radius * radius
    covered = 0
    for x, y in points:
        count = 0
        for gx, gy in positions:
            if (x - gx) ** 2 + (y - gy) ** 2 <= radius_sq:
                count += 1
                if count >= min_candidate_gnbs:
                    covered += 1
                    break

    return covered / len(points)


def tune_candidate_radius(
    positions: list[list[float]] | list[tuple[float, float]],
    net_path: Path,
    base_radius: float,
    min_candidate_gnbs: int = DEFAULT_MIN_CANDIDATE_GNBS,
    min_coverage_fraction: float = DEFAULT_MIN_CANDIDATE_COVERAGE_FRACTION,
    radius_step: float = DEFAULT_RADIUS_STEP,
) -> tuple[float, float]:
    if min_candidate_gnbs <= 1:
        return float(base_radius), 1.0
    if not (0.0 < min_coverage_fraction <= 1.0):
        raise ValueError("--min-candidate-coverage-fraction must be in (0, 1]")

    points = sample_sumo_net_points(net_path)
    radius = float(base_radius)
    max_radius = max(radius * 3.0, radius + 250.0)

    best_fraction = candidate_coverage_fraction(
        positions,
        points,
        radius,
        min_candidate_gnbs,
    )
    while best_fraction < min_coverage_fraction and radius < max_radius:
        radius = min(radius + radius_step, max_radius)
        best_fraction = candidate_coverage_fraction(
            positions,
            points,
            radius,
            min_candidate_gnbs,
        )

    return round(radius, 3), best_fraction


def prepare_local_city(
    city: str = DEFAULT_CITY,
    profile: str = "midday",
    osm_path: Path | None = None,
    output_dir: Path | None = None,
    begin: int = 0,
    end: int = 2500,
    step_length: float = 1.0,
    vehicle_period: float = 4.0,
    person_period: float = 8.0,
    seed: int = 42,
    n_gnbs: int | None = None,
    coverage_radius: float | None = None,
    min_candidate_gnbs: int = DEFAULT_MIN_CANDIDATE_GNBS,
    min_candidate_coverage_fraction: float = DEFAULT_MIN_CANDIDATE_COVERAGE_FRACTION,
    fixed_ues: int = 0,
    prbs_per_gnb: int = 150,
    pedestrians: bool = True,
    force: bool = False,
) -> dict:
    """Create SUMO files for one local city_senario map and return layout."""

    ensure_local_tools()
    if profile not in DEMAND_PROFILES:
        valid = ", ".join(profile_names())
        raise KeyError(f"Unknown demand profile '{profile}'. Valid profiles: {valid}")

    cfg = city_config(city)
    osm_path = Path(osm_path or cfg["osm_path"]).resolve()
    output_dir = Path(output_dir or (MOBILITY_ROOT / f"{city}_{profile}")).resolve()
    n_gnbs = int(n_gnbs if n_gnbs is not None else cfg["n_gnbs"])
    base_coverage_radius = float(cfg["coverage_radius"])
    coverage_radius_override = coverage_radius is not None
    coverage_radius = float(coverage_radius) if coverage_radius_override else base_coverage_radius

    output_dir.mkdir(parents=True, exist_ok=True)

    if not osm_path.exists():
        raise FileNotFoundError(f"OSM map not found: {osm_path}")
    if n_gnbs <= 0:
        raise ValueError("--n-gnbs must be positive")
    if fixed_ues < 0:
        raise ValueError("--fixed-ues must be zero or positive")

    net_file = output_dir / f"{city}.net.xml"
    vehicles_file = output_dir / "vehicles.rou.xml"
    vehicle_trips_file = output_dir / "vehicles.trips.xml"
    persons_file = output_dir / "persons.rou.xml"
    person_trips_file = output_dir / "persons.trips.xml"
    sumocfg_file = output_dir / "sim.sumocfg"
    layout_file = output_dir / "gnb_layout.json"

    if net_file.exists() and not force:
        print(f"Using existing {net_file}")
    else:
        run_command(
            [
                "netconvert",
                "--osm-files",
                str(osm_path),
                "--output-file",
                str(net_file),
                "--ignore-errors",
                "--keep-edges.by-vclass",
                "passenger",
            ]
            + (["--sidewalks.guess"] if pedestrians else [])
        )
        added_edges = append_extra_osm_edges_to_net(osm_path, net_file)
        print(f"Added {added_edges} OSM pedestrian/bicycle/rail edges to {net_file}")

    if not net_file.exists() or net_file.stat().st_size == 0:
        raise RuntimeError(f"SUMO network build did not create {net_file}.")

    route_files = generate_profiled_random_routes(
        net_file=net_file,
        output_dir=output_dir,
        profile_name=profile,
        begin=begin,
        end=end,
        seed=seed,
        pedestrians=pedestrians and person_period > 0,
    )

    write_sumocfg(
        sumocfg_file,
        net_file=net_file.name,
        route_files=route_files,
        begin=begin,
        end=end,
        step_length=step_length,
    )

    gnb_layout = build_dense_hex_gnb_layout(
        parse_conv_boundary(net_file),
        n_gnbs,
        prbs_per_gnb,
        coverage_radius,
    )

    candidate_coverage_fraction_value = None
    if not coverage_radius_override:
        tuned_radius, candidate_coverage_fraction_value = tune_candidate_radius(
            gnb_layout["gnb_positions"],
            net_file,
            coverage_radius,
            min_candidate_gnbs=min_candidate_gnbs,
            min_coverage_fraction=min_candidate_coverage_fraction,
        )
        gnb_layout["coverage_radius"] = [tuned_radius] * len(gnb_layout["gnb_positions"])
        coverage_radius = tuned_radius

    layout = {
        "city": city,
        "demand_profile": profile,
        "demand_profile_description": DEMAND_PROFILES[profile]["description"],
        "source_osm_path": repo_relative(osm_path),
        "sumo_config_path": repo_relative(sumocfg_file),
        "sumo_net_path": repo_relative(net_file),
        "n_ues": int(fixed_ues),
        "slices": (
            [{"type": "eMBB", "count": 3}, {"type": "URLLC", "count": 1}]
            if pedestrians
            else [{"type": "eMBB", "count": 4}]
        ),
        "sumo_auto_add_ues": True,
        "sumo_vehicle_slice_type": "eMBB",
        "sumo_person_slice_type": "URLLC",
        "sumo_vehicle_speed_factor": DEMAND_PROFILES[profile]["vehicle_speed_factor"],
        "sumo_demand_segments": {
            "vehicles": DEMAND_PROFILES[profile]["vehicle_segments"],
            "persons": DEMAND_PROFILES[profile]["person_segments"],
        },
        "candidate_target": {
            "min_candidate_gnbs": int(min_candidate_gnbs),
            "min_coverage_fraction": float(min_candidate_coverage_fraction),
            "achieved_coverage_fraction": candidate_coverage_fraction_value,
            "auto_tuned_radius": not coverage_radius_override,
            "base_coverage_radius": base_coverage_radius,
        },
        **gnb_layout,
    }
    layout_file.write_text(json.dumps(layout, indent=2), encoding="utf-8")

    print(f"\nPrepared local SUMO city scenario: {city} [{profile}]")
    print(f"- OSM:         {osm_path}")
    print(f"- network:     {net_file}")
    print(f"- routes:      {', '.join(route_files)}")
    print(f"- SUMO config: {sumocfg_file}")
    print(f"- gNB layout:  {layout_file}")
    print(
        f"- gNB radius:  {coverage_radius:.1f} m "
        f"for >={min_candidate_gnbs} candidate coverage"
    )
    print(f"\nUse as {cfg['scenario_name']}_{profile}.")
    return layout


def load_local_city_scenario(
    city: str = DEFAULT_CITY,
    profile: str = "midday",
    city_dir: Path | None = None,
    fallback_name: str | None = None,
) -> dict:
    cfg = city_config(city)
    city_dir = Path(city_dir or (MOBILITY_ROOT / f"{city}_{profile}"))
    fallback_name = fallback_name or f"{cfg['scenario_name']}_{profile}"
    layout_path = city_dir / "gnb_layout.json"

    if layout_path.exists():
        with layout_path.open("r", encoding="utf-8") as f:
            layout = json.load(f)

        return make_scenario(
            n_gnbs=len(layout["gnb_positions"]),
            gnb_positions=[tuple(pos) for pos in layout["gnb_positions"]],
            coverage_radius=layout["coverage_radius"],
            carrier_ids=layout["carrier_ids"],
            max_prbs_per_gnb=layout["max_prbs_per_gnb"],
            n_ues=int(layout.get("n_ues", 0)),
            ue_distribution=fallback_name,
            slices=layout.get("slices", DEFAULT_SLICES),
            degradation_zones=layout.get("degradation_zones", []),
            mobility_backend="sumo",
            sumo_config_path=layout.get("sumo_config_path", repo_relative(city_dir / "sim.sumocfg")),
            sumo_auto_add_ues=bool(layout.get("sumo_auto_add_ues", True)),
            sumo_vehicle_slice_type=layout.get("sumo_vehicle_slice_type", "eMBB"),
            sumo_person_slice_type=layout.get("sumo_person_slice_type", "URLLC"),
            demand_profile=layout.get("demand_profile", profile),
            sumo_demand_segments=layout.get("sumo_demand_segments"),
            sumo_vehicle_speed_factor=layout.get("sumo_vehicle_speed_factor"),
        )

    return make_scenario(
        n_gnbs=6,
        gnb_positions=[
            (150.0, 150.0),
            (450.0, 150.0),
            (750.0, 150.0),
            (150.0, 450.0),
            (450.0, 450.0),
            (750.0, 450.0),
        ],
        coverage_radius=[220.0] * 6,
        carrier_ids=[0] * 6,
        max_prbs_per_gnb=[150] * 6,
        n_ues=0,
        ue_distribution=fallback_name,
        slices=DEFAULT_SLICES,
        mobility_backend="sumo",
        sumo_config_path=repo_relative(city_dir / "sim.sumocfg"),
        sumo_auto_add_ues=True,
        sumo_vehicle_slice_type="eMBB",
        sumo_person_slice_type="URLLC",
        demand_profile=profile,
    )


def prepare_muncgin_city(*args, **kwargs) -> dict:
    """Backward-compatible alias for prepare_local_city('muncgin_city', ...)."""
    return prepare_local_city("muncgin_city", *args, **kwargs)


def load_muncgin_city_scenario(
    city_dir: Path = DEFAULT_OUTPUT_DIR,
    fallback_name: str = DEFAULT_SCENARIO_NAME,
) -> dict:
    """Backward-compatible alias for load_local_city_scenario('muncgin_city', ...)."""
    return load_local_city_scenario(
        "muncgin_city",
        city_dir=city_dir,
        fallback_name=fallback_name,
    )


scenario_sumo_muncgin_city_midday = load_local_city_scenario("muncgin_city", "midday")
scenario_sumo_muncgin_city_night = load_local_city_scenario("muncgin_city", "night")
scenario_sumo_berlin_city_midday = load_local_city_scenario("berlin_city", "midday")
scenario_sumo_berlin_city_night = load_local_city_scenario("berlin_city", "night")
scenario_sumo_deggendorf_city_midday = load_local_city_scenario("deggendorf_city", "midday")
scenario_sumo_deggendorf_city_night = load_local_city_scenario("deggendorf_city", "night")

scenario_sumo_muncgin_city = scenario_sumo_muncgin_city_midday
scenario_sumo_berlin_city = scenario_sumo_berlin_city_midday
scenario_sumo_deggendorf_city = scenario_sumo_deggendorf_city_midday


def scenario_has_prepared_sumo_map(scenario: dict) -> bool:
    sumocfg_path = Path(scenario.get("sumo_config_path", ""))
    if not sumocfg_path.is_absolute():
        sumocfg_path = REPO_ROOT / sumocfg_path
    if not sumocfg_path.exists():
        return False

    try:
        root = ET.parse(sumocfg_path).getroot()
    except ET.ParseError:
        return False

    net_file = root.find(".//net-file")
    if net_file is None or not net_file.get("value"):
        return False

    net_path = Path(net_file.get("value"))
    if not net_path.is_absolute():
        net_path = sumocfg_path.parent / net_path

    return net_path.exists()


_ALL_SCENARIOS = {
    "scenario_sumo_muncgin_city_midday": scenario_sumo_muncgin_city_midday,
    "scenario_sumo_muncgin_city_night": scenario_sumo_muncgin_city_night,
    "scenario_sumo_berlin_city_midday": scenario_sumo_berlin_city_midday,
    "scenario_sumo_berlin_city_night": scenario_sumo_berlin_city_night,
    "scenario_sumo_deggendorf_city_midday": scenario_sumo_deggendorf_city_midday,
    "scenario_sumo_deggendorf_city_night": scenario_sumo_deggendorf_city_night,
}

scenarios = {
    name: scenario
    for name, scenario in _ALL_SCENARIOS.items()
    if scenario_has_prepared_sumo_map(scenario)
}


def main() -> None:
    args = parse_args()
    selected_cities = city_names() if args.city == "all" else [args.city]
    selected_profiles = profile_names() if args.profile == "all" else [args.profile]

    if args.city == "all" and (args.osm_path or args.output_dir):
        raise ValueError("--osm-path and --output-dir can only be used with one --city")
    if args.profile == "all" and args.output_dir:
        raise ValueError("--output-dir can only be used with one --profile")

    for city in selected_cities:
        cfg = city_config(city)
        for profile in selected_profiles:
            prepare_local_city(
                city=city,
                profile=profile,
                osm_path=Path(args.osm_path) if args.osm_path else cfg["osm_path"],
                output_dir=Path(args.output_dir) if args.output_dir else MOBILITY_ROOT / f"{city}_{profile}",
                begin=args.begin,
                end=args.end,
                step_length=args.step_length,
                vehicle_period=args.vehicle_period,
                person_period=args.person_period,
                seed=args.seed,
                n_gnbs=args.n_gnbs,
                coverage_radius=args.coverage_radius,
                min_candidate_gnbs=args.min_candidate_gnbs,
                min_candidate_coverage_fraction=args.min_candidate_coverage_fraction,
                fixed_ues=args.fixed_ues,
                prbs_per_gnb=args.prbs_per_gnb,
                pedestrians=args.pedestrians,
                force=args.force,
            )


if __name__ == "__main__":
    main()
