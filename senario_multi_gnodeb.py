import json
import math
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
from pathlib import Path

from senario_sumo import (
    scenario_sumo_berlin_city,
    scenario_sumo_deggendorf_city,
    scenario_sumo_muncgin_city,
)


scenarios = {
    "scenario_sumo_muncgin_city": scenario_sumo_muncgin_city,
    "scenario_sumo_berlin_city": scenario_sumo_berlin_city,
    "scenario_sumo_deggendorf_city": scenario_sumo_deggendorf_city,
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


def resolve_sumo_net_path(scenario):
    sumocfg_path = Path(scenario["sumo_config_path"])
    if not sumocfg_path.is_absolute():
        sumocfg_path = Path(__file__).resolve().parent / sumocfg_path
    if not sumocfg_path.exists():
        raise FileNotFoundError(f"SUMO config not found: {sumocfg_path}")

    root = ET.parse(sumocfg_path).getroot()
    net_file = root.find(".//net-file")
    if net_file is None or not net_file.get("value"):
        raise ValueError(f"No <net-file> entry found in {sumocfg_path}")

    net_path = Path(net_file.get("value"))
    if not net_path.is_absolute():
        net_path = sumocfg_path.parent / net_path
    if not net_path.exists():
        raise FileNotFoundError(f"SUMO network not found: {net_path}")

    return net_path


def read_sumo_lanes(net_path):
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


def scenario_bounds(scenario, lanes, osm_highways=None):
    xs = []
    ys = []

    for lane in lanes:
        for x, y in lane:
            xs.append(x)
            ys.append(y)

    for highway in osm_highways or []:
        for x, y in highway["points"]:
            xs.append(x)
            ys.append(y)

    for (x, y), radius in zip(scenario["gnb_positions"], scenario["coverage_radius"]):
        for hx, hy in hexagon_vertices(x, y, radius):
            xs.append(hx)
            ys.append(hy)

    for zone in scenario.get("degradation_zones", []):
        zx = float(zone["x"])
        zy = float(zone["y"])
        zr = float(zone["radius"])
        xs.extend([zx - zr, zx + zr])
        ys.extend([zy - zr, zy + zr])

    if not xs:
        return -100.0, 700.0, -100.0, 700.0

    pad = 0.05 * max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad


def resolve_source_osm_path(scenario):
    sumocfg_path = Path(scenario["sumo_config_path"])
    if not sumocfg_path.is_absolute():
        sumocfg_path = Path(__file__).resolve().parent / sumocfg_path

    layout_path = sumocfg_path.parent / "gnb_layout.json"
    if not layout_path.exists():
        return None

    with layout_path.open("r", encoding="utf-8") as f:
        layout = json.load(f)

    source_osm_path = layout.get("source_osm_path")
    if not source_osm_path:
        return None

    source_osm_path = Path(source_osm_path)
    if not source_osm_path.is_absolute():
        source_osm_path = Path(__file__).resolve().parent / source_osm_path

    return source_osm_path if source_osm_path.exists() else None


def read_osm_highways(osm_path, net_path):
    try:
        import sumolib
    except ImportError:
        sumolib = None

    sumo_net = sumolib.net.readNet(str(net_path)) if sumolib is not None else None
    fallback_projector = build_boundary_projector(net_path)
    root = ET.parse(osm_path).getroot()

    nodes = {}
    for node in root.findall("node"):
        node_id = node.get("id")
        lat = node.get("lat")
        lon = node.get("lon")
        if node_id and lat and lon:
            lon = float(lon)
            lat = float(lat)
            try:
                if sumo_net is None:
                    raise RuntimeError("sumolib is unavailable")
                x, y = sumo_net.convertLonLat2XY(lon, lat)
            except (ModuleNotFoundError, RuntimeError):
                x, y = fallback_projector(lon, lat)
            nodes[node_id] = (x, y)

    highways = []
    for way in root.findall("way"):
        highway_tag = way.find("tag[@k='highway']")
        if highway_tag is None:
            continue

        points = []
        for nd in way.findall("nd"):
            point = nodes.get(nd.get("ref"))
            if point is not None:
                points.append(point)

        if len(points) >= 2:
            highways.append({"points": points, "type": highway_tag.get("v", "road")})

    return highways


def build_boundary_projector(net_path):
    location = ET.parse(net_path).getroot().find("location")
    if location is None:
        raise ValueError(f"Could not read SUMO location metadata from {net_path}")

    lon_min, lat_min, lon_max, lat_max = [
        float(value) for value in location.get("origBoundary").split(",")
    ]
    x_min, y_min, x_max, y_max = [
        float(value) for value in location.get("convBoundary").split(",")
    ]

    def project(lon, lat):
        x_ratio = (lon - lon_min) / max(lon_max - lon_min, 1e-9)
        y_ratio = (lat - lat_min) / max(lat_max - lat_min, 1e-9)
        x = x_min + x_ratio * (x_max - x_min)
        y = y_min + y_ratio * (y_max - y_min)
        return x, y

    return project


class SumoMapProjector:
    def __init__(self, bounds, width, height, margin=44):
        self.x_min, self.x_max, self.y_min, self.y_max = bounds
        self.width = width
        self.height = height
        sx = (width - 2 * margin) / max(self.x_max - self.x_min, 1.0)
        sy = (height - 2 * margin) / max(self.y_max - self.y_min, 1.0)
        self.scale = min(sx, sy)
        self.x_offset = (width - (self.x_max - self.x_min) * self.scale) / 2.0
        self.y_offset = (height - (self.y_max - self.y_min) * self.scale) / 2.0

    def __call__(self, x, y):
        px = self.x_offset + (x - self.x_min) * self.scale
        py = self.height - (self.y_offset + (y - self.y_min) * self.scale)
        return int(round(px)), int(round(py))


def draw_centered_text(draw, xy, text, fill):
    from PIL import ImageFont

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except OSError:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    x = xy[0] - (bbox[2] - bbox[0]) / 2
    y = xy[1] - (bbox[3] - bbox[1]) / 2
    draw.text((x, y), text, fill=fill, font=font)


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


def osm_highway_style(highway_type):
    major = {
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "motorway_link",
        "trunk_link",
        "primary_link",
        "secondary_link",
        "tertiary_link",
    }
    minor = {"residential", "unclassified", "living_street"}
    pedestrian = {"footway", "path", "pedestrian", "steps", "cycleway"}

    if highway_type in major:
        return (60, 72, 84, 215), 3
    if highway_type in minor:
        return (92, 106, 118, 185), 2
    if highway_type in pedestrian:
        return (130, 142, 150, 150), 1

    return (105, 118, 128, 160), 1


def rgba_css(color):
    red, green, blue, alpha = color
    return f"rgb({red},{green},{blue})", alpha / 255.0


def svg_points(points):
    return " ".join(f"{x},{y}" for x, y in points)


def svg_polyline(projector, points, color, width_px, extra_attrs=""):
    stroke, opacity = rgba_css(color)
    projected = svg_points(projector(x, y) for x, y in points)
    return (
        f'<polyline points="{projected}" fill="none" stroke="{stroke}" '
        f'stroke-opacity="{opacity:.3f}" stroke-width="{width_px}" '
        f'stroke-linecap="round" stroke-linejoin="round" {extra_attrs}/>'
    )


def scenario_map_layers(scenario):
    net_path = resolve_sumo_net_path(scenario)
    lanes = read_sumo_lanes(net_path)
    osm_path = resolve_source_osm_path(scenario)
    osm_highways = read_osm_highways(osm_path, net_path) if osm_path else []
    return net_path, osm_path, lanes, osm_highways


def plot_scenario_sumo_map(name, scenario, save_dir="scenario_maps_sumo", show=False):
    from PIL import Image, ImageDraw

    net_path, osm_path, lanes, osm_highways = scenario_map_layers(scenario)
    width, height = 1200, 900
    projector = SumoMapProjector(
        scenario_bounds(scenario, lanes, osm_highways=osm_highways),
        width,
        height,
    )

    img = Image.new("RGB", (width, height), (248, 249, 250))
    draw = ImageDraw.Draw(img, "RGBA")

    for highway in osm_highways:
        fill, width_px = osm_highway_style(highway["type"])
        draw.line([projector(x, y) for x, y in highway["points"]], fill=fill, width=width_px)

    for lane in lanes:
        draw.line([projector(x, y) for x, y in lane], fill=(34, 126, 161, 95), width=2)

    for (x, y), radius in zip(scenario["gnb_positions"], scenario["coverage_radius"]):
        points = [projector(px, py) for px, py in hexagon_vertices(x, y, radius)]
        draw.polygon(points, fill=(32, 126, 161, 26), outline=(32, 126, 161, 120))

    for zone in scenario.get("degradation_zones", []):
        zx = float(zone["x"])
        zy = float(zone["y"])
        zr = float(zone["radius"])
        x0, y0 = projector(zx - zr, zy - zr)
        x1, y1 = projector(zx + zr, zy + zr)
        draw.ellipse(
            (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)),
            fill=(217, 83, 79, 42),
            outline=(217, 83, 79, 170),
            width=2,
        )

    for idx, (x, y) in enumerate(scenario["gnb_positions"]):
        px, py = projector(x, y)
        draw.regular_polygon((px, py, 10), n_sides=3, rotation=0, fill=(198, 44, 44, 255))
        draw_centered_text(draw, (px, py - 20), f"gNB {idx}", fill=(95, 30, 30, 255))

    title = (
        f"{name} | gNBs={scenario['n_gnbs']} | UEs={scenario['n_ues']} | "
        f"slices={format_slices(scenario.get('slices', []))}"
    )
    draw.rectangle((16, 16, width - 16, 50), fill=(255, 255, 255, 225), outline=(210, 214, 220, 255))
    draw.text((26, 25), title, fill=(30, 35, 42, 255))
    map_note = f"SUMO net: {net_path}"
    if osm_path:
        map_note = f"OSM highways + SUMO lanes | {map_note}"
    draw.text((26, height - 28), map_note, fill=(82, 88, 96, 255))

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    output_path = save_path / f"{name}_sumo_map.png"
    img.save(output_path)

    if show:
        img.show()

    return output_path


def export_scenario_sumo_svg(name, scenario, save_dir="scenario_maps_sumo"):
    net_path, osm_path, lanes, osm_highways = scenario_map_layers(scenario)
    width, height = 1200, 900
    projector = SumoMapProjector(
        scenario_bounds(scenario, lanes, osm_highways=osm_highways),
        width,
        height,
    )

    title = (
        f"{name} | gNBs={scenario['n_gnbs']} | UEs={scenario['n_ues']} | "
        f"slices={format_slices(scenario.get('slices', []))}"
    )
    map_note = f"SUMO net: {net_path}"
    if osm_path:
        map_note = f"OSM highways + SUMO lanes | {map_note}"

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="rgb(248,249,250)"/>',
        '<g id="osm-highways">',
    ]

    for highway in osm_highways:
        fill, width_px = osm_highway_style(highway["type"])
        lines.append(svg_polyline(projector, highway["points"], fill, width_px))

    lines.extend(['</g>', '<g id="sumo-lanes">'])
    for lane in lanes:
        lines.append(svg_polyline(projector, lane, (34, 126, 161, 95), 2))

    lines.extend(['</g>', '<g id="gnb-coverage">'])
    coverage_fill, coverage_opacity = rgba_css((32, 126, 161, 26))
    coverage_stroke, coverage_stroke_opacity = rgba_css((32, 126, 161, 120))
    for (x, y), radius in zip(scenario["gnb_positions"], scenario["coverage_radius"]):
        points = [projector(px, py) for px, py in hexagon_vertices(x, y, radius)]
        lines.append(
            f'<polygon points="{svg_points(points)}" fill="{coverage_fill}" '
            f'fill-opacity="{coverage_opacity:.3f}" stroke="{coverage_stroke}" '
            f'stroke-opacity="{coverage_stroke_opacity:.3f}" stroke-width="1"/>'
        )

    lines.extend(['</g>', '<g id="degradation-zones">'])
    for zone in scenario.get("degradation_zones", []):
        zx = float(zone["x"])
        zy = float(zone["y"])
        zr = float(zone["radius"])
        cx, cy = projector(zx, zy)
        rx, _ = projector(zx + zr, zy)
        _, ry = projector(zx, zy + zr)
        fill, fill_opacity = rgba_css((217, 83, 79, 42))
        stroke, stroke_opacity = rgba_css((217, 83, 79, 170))
        lines.append(
            f'<ellipse cx="{cx}" cy="{cy}" rx="{abs(rx - cx)}" ry="{abs(ry - cy)}" '
            f'fill="{fill}" fill-opacity="{fill_opacity:.3f}" stroke="{stroke}" '
            f'stroke-opacity="{stroke_opacity:.3f}" stroke-width="2"/>'
        )

    lines.extend(['</g>', '<g id="gnbs">'])
    for idx, (x, y) in enumerate(scenario["gnb_positions"]):
        px, py = projector(x, y)
        triangle = [
            (px, py - 10),
            (px - 9, py + 7),
            (px + 9, py + 7),
        ]
        lines.append(
            f'<polygon points="{svg_points(triangle)}" fill="rgb(198,44,44)"/>'
        )
        lines.append(
            f'<text x="{px}" y="{py - 16}" text-anchor="middle" '
            f'font-family="DejaVu Sans, Arial, sans-serif" font-size="12" '
            f'fill="rgb(95,30,30)">gNB {idx}</text>'
        )

    lines.extend(
        [
            '</g>',
            '<g id="labels">',
            (
                f'<rect x="16" y="16" width="{width - 32}" height="34" '
                f'fill="white" fill-opacity="0.882" stroke="rgb(210,214,220)"/>'
            ),
            (
                f'<text x="26" y="37" font-family="DejaVu Sans, Arial, sans-serif" '
                f'font-size="12" fill="rgb(30,35,42)">{escape(title)}</text>'
            ),
            (
                f'<text x="26" y="{height - 18}" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="12" '
                f'fill="rgb(82,88,96)">{escape(map_note)}</text>'
            ),
            '</g>',
            '</svg>',
        ]
    )

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    output_path = save_path / f"{name}_sumo_map.svg"
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def plot_scenario_hex(name, scenario, save_dir="scenario_maps_sumo", show=False):
    return plot_scenario_sumo_map(name, scenario, save_dir=save_dir, show=show)


if __name__ == "__main__":
    print("Available scenarios:")

    for name, scenario_cfg in scenarios.items():
        warnings = validate_degradation_zones(scenario_cfg)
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

    print("\nGenerating SUMO map plots...")

    for scenario_name, scenario_cfg in scenarios.items():
        output = plot_scenario_sumo_map(
            scenario_name,
            scenario_cfg,
            save_dir="scenario_maps_sumo",
            show=False,
        )
        print(f"Saved: {output}")

        svg_output = export_scenario_sumo_svg(
            scenario_name,
            scenario_cfg,
            save_dir="scenario_maps_sumo",
        )
        print(f"Saved: {svg_output}")
