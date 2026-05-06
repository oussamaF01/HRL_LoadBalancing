#!/usr/bin/env python3
"""Export a SUMO mobility run as an animated GIF.

This intentionally uses only TraCI + Pillow so it can run outside the notebook
without matplotlib.
"""

from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sumo_wrapper import SumoMobilityWrapper


DEFAULT_GNBS = {
    "scenario_sumo_city_corner": [
        (100.0, 100.0, 330.0),
        (500.0, 100.0, 330.0),
        (100.0, 500.0, 330.0),
        (500.0, 500.0, 330.0),
    ],
    "scenario_sumo_3gnb_urban": [
        (0.0, 0.0, 350.0),
        (400.0, 0.0, 350.0),
        (200.0, 350.0, 350.0),
    ],
    "scenario_sumo_7gnb_hex_urban": [
        (0.0, 0.0, 420.0),
        (520.0, 0.0, 420.0),
        (260.0, 450.0, 420.0),
        (-260.0, 450.0, 420.0),
        (-520.0, 0.0, 420.0),
        (-260.0, -450.0, 420.0),
        (260.0, -450.0, 420.0),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a SUMO simulation GIF.")
    parser.add_argument("--config", default="scenario/mobility/sim.sumocfg")
    parser.add_argument("--net", default="scenario/mobility/city.net.xml")
    parser.add_argument(
        "--gnb-layout",
        default=None,
        help="Optional gnb_layout.json from prepare_sumo_city.py.",
    )
    parser.add_argument("--sumo-binary", default="sumo")
    parser.add_argument(
        "--scenario",
        default="all",
        help="Scenario name to export, or 'all' to export every SUMO scenario.",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--stride", type=int, default=5, help="Capture one frame every N SUMO steps.")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--width", type=int, default=900)
    parser.add_argument("--height", type=int, default=760)
    parser.add_argument("--output", default="outputs/sumo_scenarios")
    return parser.parse_args()


def read_gnb_layout(layout_path: Path):
    with layout_path.open("r", encoding="utf-8") as f:
        layout = json.load(f)

    return [
        (float(pos[0]), float(pos[1]), float(radius))
        for pos, radius in zip(layout["gnb_positions"], layout["coverage_radius"])
    ]


def read_lanes(net_path: Path):
    root = ET.parse(net_path).getroot()
    lanes = []
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        for lane in edge.findall("lane"):
            shape = lane.get("shape")
            if not shape:
                continue
            points = []
            for item in shape.split():
                x, y = item.split(",")[:2]
                points.append((float(x), float(y)))
            if len(points) >= 2:
                lanes.append(points)
    return lanes


def hexagon(x: float, y: float, radius: float):
    return [
        (
            x + radius * math.cos(math.radians(60 * i)),
            y + radius * math.sin(math.radians(60 * i)),
        )
        for i in range(6)
    ]


def world_bounds(lanes, gnbs):
    xs, ys = [], []
    for lane in lanes:
        for x, y in lane:
            xs.append(x)
            ys.append(y)
    for x, y, radius in gnbs:
        for hx, hy in hexagon(x, y, radius):
            xs.append(hx)
            ys.append(hy)

    if not xs:
        return -100.0, 700.0, -100.0, 700.0

    pad = 40.0
    return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad


class Projector:
    def __init__(self, bounds, width: int, height: int, margin: int = 36):
        self.x_min, self.x_max, self.y_min, self.y_max = bounds
        self.width = width
        self.height = height
        self.margin = margin
        sx = (width - 2 * margin) / max(self.x_max - self.x_min, 1.0)
        sy = (height - 2 * margin) / max(self.y_max - self.y_min, 1.0)
        self.scale = min(sx, sy)
        plot_w = (self.x_max - self.x_min) * self.scale
        plot_h = (self.y_max - self.y_min) * self.scale
        self.x_offset = (width - plot_w) / 2.0
        self.y_offset = (height - plot_h) / 2.0

    def __call__(self, x: float, y: float):
        px = self.x_offset + (x - self.x_min) * self.scale
        py = self.height - (self.y_offset + (y - self.y_min) * self.scale)
        return int(round(px)), int(round(py))


def draw_polyline(draw, projector, points, fill, width=2):
    draw.line([projector(x, y) for x, y in points], fill=fill, width=width, joint="curve")


def draw_centered_text(draw, xy, text, fill):
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    x = xy[0] - (bbox[2] - bbox[0]) / 2
    y = xy[1] - (bbox[3] - bbox[1]) / 2
    draw.text((x, y), text, fill=fill, font=font)


def render_frame(width, height, projector, lanes, gnbs, mobility, step):
    img = Image.new("RGB", (width, height), (248, 249, 250))
    draw = ImageDraw.Draw(img, "RGBA")

    for x, y, radius in gnbs:
        pts = [projector(px, py) for px, py in hexagon(x, y, radius)]
        draw.polygon(pts, fill=(69, 123, 157, 24), outline=(69, 123, 157, 95))

    for lane in lanes:
        draw_polyline(draw, projector, lane, fill=(92, 99, 112, 180), width=3)

    for idx, (x, y, _radius) in enumerate(gnbs):
        px, py = projector(x, y)
        draw.regular_polygon((px, py, 9), n_sides=3, rotation=0, fill=(204, 45, 45, 255))
        draw_centered_text(draw, (px, py - 18), f"gNB {idx}", fill=(95, 30, 30, 255))

    for vehicle_id, data in mobility.get("vehicles", {}).items():
        px, py = projector(float(data["x"]), float(data["y"]))
        color = (35, 118, 214, 255)
        if str(vehicle_id).startswith("flow_bus") or "bus" in str(vehicle_id):
            color = (125, 69, 183, 255)
        draw.rounded_rectangle((px - 5, py - 4, px + 5, py + 4), radius=2, fill=color)

    for _person_id, data in mobility.get("persons", {}).items():
        px, py = projector(float(data["x"]), float(data["y"]))
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=(229, 128, 36, 255))

    draw.rectangle((10, 10, 214, 54), fill=(255, 255, 255, 220), outline=(190, 190, 190, 255))
    draw.text((20, 18), f"SUMO step: {step}", fill=(32, 37, 42, 255))
    draw.text(
        (20, 34),
        f"vehicles={len(mobility.get('vehicles', {}))} persons={len(mobility.get('persons', {}))}",
        fill=(32, 37, 42, 255),
    )

    return img


def export_scenario(args, scenario_name: str, output_path: Path, lanes, gnbs=None) -> None:
    gnbs = gnbs if gnbs is not None else DEFAULT_GNBS[scenario_name]
    projector = Projector(world_bounds(lanes, gnbs), args.width, args.height)
    frames = []
    sumo = SumoMobilityWrapper(config_path=args.config, sumo_binary=args.sumo_binary)
    try:
        print(f"Exporting {scenario_name} -> {output_path}")
        sumo.start()
        for step in range(1, args.steps + 1):
            mobility = sumo.step()
            if step == 1 or step % args.stride == 0 or step == args.steps:
                frames.append(
                    render_frame(
                        args.width,
                        args.height,
                        projector,
                        lanes,
                        gnbs,
                        mobility,
                        step,
                    )
                )
    finally:
        sumo.close()

    if not frames:
        raise RuntimeError(f"No frames were captured for {scenario_name}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000 / args.fps))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved {len(frames)} frames to {output_path}")


def output_path_for_scenario(output_arg: str, scenario_name: str, steps: int, batch: bool) -> Path:
    output = Path(output_arg)
    if batch:
        output_dir = output.parent if output.suffix.lower() == ".gif" else output
        return output_dir / f"{scenario_name}_{steps}.gif"

    if output.suffix.lower() == ".gif":
        return output

    return output / f"{scenario_name}_{steps}.gif"


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.stride <= 0:
        raise ValueError("--stride must be positive")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")

    lanes = read_lanes(Path(args.net))
    scenario_arg = str(args.scenario).strip()
    batch = scenario_arg.lower() == "all"

    if batch:
        scenario_names = list(DEFAULT_GNBS)
    else:
        if scenario_arg not in DEFAULT_GNBS and args.gnb_layout is None:
            valid = ", ".join(["all", *DEFAULT_GNBS])
            raise ValueError(
                f"Unknown scenario '{scenario_arg}'. Valid choices: {valid}, "
                "or pass --gnb-layout for a generated city scenario."
            )
        scenario_names = [scenario_arg]

    custom_gnbs = read_gnb_layout(Path(args.gnb_layout)) if args.gnb_layout else None

    for scenario_name in scenario_names:
        output_path = output_path_for_scenario(
            args.output,
            scenario_name,
            args.steps,
            batch=batch,
        )
        export_scenario(args, scenario_name, output_path, lanes, gnbs=custom_gnbs)


if __name__ == "__main__":
    main()
