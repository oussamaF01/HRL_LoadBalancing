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

DEFAULT_SLICES = [
    {"type": "eMBB", "count": 3},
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
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--end", type=int, default=1800)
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
        help="Override city default coverage radius in SUMO meters.",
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


def prepare_local_city(
    city: str = DEFAULT_CITY,
    osm_path: Path | None = None,
    output_dir: Path | None = None,
    begin: int = 0,
    end: int = 1800,
    step_length: float = 1.0,
    vehicle_period: float = 4.0,
    person_period: float = 8.0,
    seed: int = 42,
    n_gnbs: int | None = None,
    coverage_radius: float | None = None,
    fixed_ues: int = 0,
    prbs_per_gnb: int = 150,
    pedestrians: bool = True,
    force: bool = False,
) -> dict:
    """Create SUMO files for one local city_senario map and return layout."""

    ensure_local_tools()

    cfg = city_config(city)
    osm_path = Path(osm_path or cfg["osm_path"]).resolve()
    output_dir = Path(output_dir or (MOBILITY_ROOT / city)).resolve()
    n_gnbs = int(n_gnbs if n_gnbs is not None else cfg["n_gnbs"])
    coverage_radius = (
        float(coverage_radius)
        if coverage_radius is not None
        else float(cfg["coverage_radius"])
    )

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

    if not net_file.exists() or net_file.stat().st_size == 0:
        raise RuntimeError(f"SUMO network build did not create {net_file}.")

    route_files = [vehicles_file.name]
    run_command(
        [
            sys.executable,
            str(RANDOM_TRIPS),
            "--net-file",
            str(net_file),
            "--route-file",
            str(vehicles_file),
            "--output-trip-file",
            str(vehicle_trips_file),
            "--begin",
            str(begin),
            "--end",
            str(end),
            "--period",
            str(vehicle_period),
            "--seed",
            str(seed),
            "--validate",
            "--vehicle-class",
            "passenger",
            "--prefix",
            "veh",
        ]
    )

    if pedestrians and person_period > 0:
        run_command(
            [
                sys.executable,
                str(RANDOM_TRIPS),
                "--net-file",
                str(net_file),
                "--route-file",
                str(persons_file),
                "--output-trip-file",
                str(person_trips_file),
                "--begin",
                str(begin),
                "--end",
                str(end),
                "--period",
                str(person_period),
                "--seed",
                str(seed + 1),
                "--validate",
                "--pedestrians",
                "--prefix",
                "person",
            ]
        )
        route_files.append(persons_file.name)

    write_sumocfg(
        sumocfg_file,
        net_file=net_file.name,
        route_files=route_files,
        begin=begin,
        end=end,
        step_length=step_length,
    )

    layout = {
        "city": city,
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
        **build_dense_hex_gnb_layout(parse_conv_boundary(net_file), n_gnbs, prbs_per_gnb, coverage_radius),
    }
    layout_file.write_text(json.dumps(layout, indent=2), encoding="utf-8")

    print(f"\nPrepared local SUMO city scenario: {city}")
    print(f"- OSM:         {osm_path}")
    print(f"- network:     {net_file}")
    print(f"- routes:      {', '.join(route_files)}")
    print(f"- SUMO config: {sumocfg_file}")
    print(f"- gNB layout:  {layout_file}")
    print(f"\nUse as {cfg['scenario_name']}.")
    return layout


def load_local_city_scenario(
    city: str = DEFAULT_CITY,
    city_dir: Path | None = None,
    fallback_name: str | None = None,
) -> dict:
    cfg = city_config(city)
    city_dir = Path(city_dir or (MOBILITY_ROOT / city))
    fallback_name = fallback_name or cfg["scenario_name"]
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


scenario_sumo_muncgin_city = load_local_city_scenario("muncgin_city")
scenario_sumo_berlin_city = load_local_city_scenario("berlin_city")
scenario_sumo_deggendorf_city = load_local_city_scenario("deggendorf_city")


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
    "scenario_sumo_muncgin_city": scenario_sumo_muncgin_city,
    "scenario_sumo_berlin_city": scenario_sumo_berlin_city,
    "scenario_sumo_deggendorf_city": scenario_sumo_deggendorf_city,
}

scenarios = {
    name: scenario
    for name, scenario in _ALL_SCENARIOS.items()
    if scenario_has_prepared_sumo_map(scenario)
}


def main() -> None:
    args = parse_args()
    selected_cities = city_names() if args.city == "all" else [args.city]

    if args.city == "all" and (args.osm_path or args.output_dir):
        raise ValueError("--osm-path and --output-dir can only be used with one --city")

    for city in selected_cities:
        cfg = city_config(city)
        prepare_local_city(
            city=city,
            osm_path=Path(args.osm_path) if args.osm_path else cfg["osm_path"],
            output_dir=Path(args.output_dir) if args.output_dir else MOBILITY_ROOT / city,
            begin=args.begin,
            end=args.end,
            step_length=args.step_length,
            vehicle_period=args.vehicle_period,
            person_period=args.person_period,
            seed=args.seed,
            n_gnbs=args.n_gnbs,
            coverage_radius=args.coverage_radius,
            fixed_ues=args.fixed_ues,
            prbs_per_gnb=args.prbs_per_gnb,
            pedestrians=args.pedestrians,
            force=args.force,
        )


if __name__ == "__main__":
    main()
