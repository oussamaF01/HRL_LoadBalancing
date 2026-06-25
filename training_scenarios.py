"""
Training scenario definitions for the HRL worker agent.

Each scenario creates a specific pattern of SLA degradation across
all three slices so the worker learns to handle every mode.

Usage
-----
    from training_scenarios import SCENARIOS, build_scenario, remove_scenario_ues

    ids, zone_map = build_scenario(base_env, SCENARIOS["full_stress"],
                                   gnb_pos, radii, rng)
    # ... run simulation ...
    remove_scenario_ues(base_env, ids)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

# ── slice CBR bit-rates (must match SLICE_SLA in worker_env.py) ───────────────
SLICE_BIT_RATE: Dict[str, float] = {
    "eMBB":  1_000_000.0,   # 1 Mbps
    "URLLC":   250_000.0,   # 250 kbps
    "mMTC":     50_000.0,   # 50 kbps  (wrapper uses "mMTC", worker uses "MMTC")
}


# ── Zone ──────────────────────────────────────────────────────────────────────

@dataclass
class UEZone:
    """One group of UEs sharing the same placement and mobility parameters."""
    tag: str                # label shown in plots
    n_ues: int
    slices: List[str]       # cycled across n_ues (use wrapper names: eMBB/URLLC/mMTC)
    radius_frac: float      # placement radius as fraction of gNB coverage radius
    gnb_anchor: int         # index into gnb_pos array (0-based)
    vmax_mps: float = 0.0   # random-walk speed [m/s]; 0 = static
    description: str = ""

    # filled at runtime by build_scenario():
    ue_ids: List[int] = field(default_factory=list, repr=False)


# ── Scenario ──────────────────────────────────────────────────────────────────

@dataclass
class TrainingScenario:
    """
    A named collection of UE zones plus metadata used by the notebook.

    curriculum_level:
        1 = single degradation type (easy, warm-up)
        2 = two degradation types (medium)
        3 = all four modes active (full training scenario)
    """
    name: str
    description: str
    zones: List[UEZone]
    episode_steps: int = 250
    expected_modes: List[str] = field(default_factory=list)
    curriculum_level: int = 1
    color: str = "steelblue"


# ── Scenario catalogue ────────────────────────────────────────────────────────

SCENARIOS: Dict[str, TrainingScenario] = {

    # ── Curriculum 1: load imbalance only ────────────────────────────────────
    "load_imbalance": TrainingScenario(
        name="Load Imbalance",
        description=(
            "9 UEs packed on gNB-0 (6 eMBB + 3 URLLC). "
            "Neighbors gNB-1/2/3 are empty → clear offload targets. "
            "Trains LOAD_OFFLOAD and LATENCY_PROTECT."
        ),
        curriculum_level=1,
        color="mediumpurple",
        expected_modes=["LOAD_OFFLOAD", "LATENCY_PROTECT"],
        episode_steps=250,
        zones=[
            UEZone("cluster_eMBB",  6, ["eMBB"],  0.22, 0,
                   description="close to gNB-0, many UEs → PRB starvation"),
            UEZone("cluster_URLLC", 3, ["URLLC"], 0.30, 0,
                   description="URLLC on overloaded gNB → delay SLA violation"),
            UEZone("control",       4, ["eMBB"],  0.25, 15,
                   description="well-served control group, scores ≈ 0"),
        ],
    ),

    # ── Curriculum 2a: cell-edge / throughput degradation ────────────────────
    "cell_edge": TrainingScenario(
        name="Cell Edge — Throughput Repair",
        description=(
            "eMBB and URLLC UEs at 88–93 % of coverage radius. "
            "SINR ≈ 2–6 dB → MCS low → throughput below SLA. "
            "Adjacent gNB provides ≥ 8 dB gain → clear HO benefit. "
            "Trains THROUGHPUT_REPAIR."
        ),
        curriculum_level=2,
        color="steelblue",
        expected_modes=["THROUGHPUT_REPAIR", "LATENCY_PROTECT"],
        episode_steps=250,
        zones=[
            UEZone("edge_eMBB",  5, ["eMBB"],  0.91, 4, vmax_mps=1.0,
                   description="slow mobility at cell boundary"),
            UEZone("edge_URLLC", 3, ["URLLC"], 0.89, 4, vmax_mps=1.0,
                   description="URLLC at edge → both throughput and delay degrade"),
            UEZone("control",    4, ["eMBB"],  0.25, 12,
                   description="control group"),
        ],
    ),

    # ── Curriculum 2b: coverage boundary / connectivity ───────────────────────
    "coverage_boundary": TrainingScenario(
        name="Coverage Boundary — Connectivity Restore",
        description=(
            "mMTC UEs at 96–98 % of coverage radius → intermittent disconnect. "
            "Neighboring gNB has partial overlap → connectivity restore possible. "
            "Trains CONNECTIVITY_RESTORE and THROUGHPUT_REPAIR."
        ),
        curriculum_level=2,
        color="tomato",
        expected_modes=["CONNECTIVITY_RESTORE", "THROUGHPUT_REPAIR"],
        episode_steps=250,
        zones=[
            UEZone("boundary_mMTC", 5, ["mMTC"], 0.97, 8, vmax_mps=0.5,
                   description="mMTC at coverage edge, slow drift"),
            UEZone("boundary_eMBB", 3, ["eMBB"], 0.93, 8,
                   description="eMBB at edge → poor SINR"),
            UEZone("control",       4, ["eMBB"], 0.25, 20,
                   description="control group"),
        ],
    ),

    # ── Curriculum 3: full stress — all four modes simultaneously ─────────────
    "full_stress": TrainingScenario(
        name="Full Stress — All Modes (Training Scenario)",
        description=(
            "Zone A: 9 UEs on gNB-0 → LOAD_OFFLOAD + LATENCY_PROTECT. "
            "Zone B: 6 edge UEs on gNB-4 → THROUGHPUT_REPAIR. "
            "Zone C: 5 boundary mMTC on gNB-8 → CONNECTIVITY_RESTORE. "
            "Zone D: 4 control UEs — agent learns when NOT to act."
        ),
        curriculum_level=3,
        color="crimson",
        expected_modes=[
            "LOAD_OFFLOAD", "LATENCY_PROTECT",
            "THROUGHPUT_REPAIR", "CONNECTIVITY_RESTORE",
        ],
        episode_steps=300,
        zones=[
            # Zone A — overloaded gNB
            UEZone("A_cluster_eMBB",  6, ["eMBB"],  0.22, 0,
                   description="packed on gNB-0"),
            UEZone("A_cluster_URLLC", 3, ["URLLC"], 0.30, 0,
                   description="URLLC on overloaded gNB-0"),
            # Zone B — cell edge
            UEZone("B_edge_eMBB",     4, ["eMBB"],  0.91, 4, vmax_mps=1.0,
                   description="cell edge, slow mobility"),
            UEZone("B_edge_URLLC",    2, ["URLLC"], 0.89, 4, vmax_mps=1.0,
                   description="URLLC at edge"),
            # Zone C — coverage boundary
            UEZone("C_boundary_mMTC", 3, ["mMTC"],  0.97, 8, vmax_mps=0.5,
                   description="mMTC near coverage limit"),
            UEZone("C_boundary_eMBB", 2, ["eMBB"],  0.93, 8,
                   description="eMBB near coverage limit"),
            # Zone D — control (should not be selected often)
            UEZone("D_control",       4, ["eMBB"],  0.25, 15,
                   description="well-served, heuristic should ignore"),
        ],
    ),
    # ── Mini: 3-gNB synthetic topology — all 4 modes, fast training ─────────────
    "mini": TrainingScenario(
        name="Mini — 3 gNB synthetic (all 4 modes)",
        description=(
            "3 gNBs in a triangle (no city file needed). "
            "gNB-0 overloaded (8 UEs) → LOAD_OFFLOAD + LATENCY_PROTECT. "
            "gNB-1 edge eMBB at 92 % radius → THROUGHPUT_REPAIR. "
            "gNB-2 mMTC at 99 % radius → CONNECTIVITY_RESTORE. "
            "15 UEs total — fast steps, clear mode diversity."
        ),
        curriculum_level=2,
        color="darkorange",
        expected_modes=[
            "LOAD_OFFLOAD", "LATENCY_PROTECT",
            "THROUGHPUT_REPAIR", "CONNECTIVITY_RESTORE",
        ],
        episode_steps=200,
        zones=[
            # gNB-0 — overloaded core
            UEZone("core_eMBB",  6, ["eMBB"],  0.20, 0, 0.0,
                   "dense eMBB cluster on gNB-0 → PRB starvation"),
            UEZone("core_URLLC", 2, ["URLLC"], 0.25, 0, 0.0,
                   "URLLC on overloaded gNB-0 → delay SLA violated"),
            # gNB-1 — cell edge (throughput repair)
            UEZone("edge_eMBB",  4, ["eMBB"],  0.92, 1, 0.5,
                   "eMBB at 92 % radius of gNB-1 → poor SINR → low throughput"),
            # gNB-2 — coverage boundary (connectivity restore)
            UEZone("boundary_mMTC", 3, ["mMTC"], 0.99, 2, 0.3,
                   "mMTC at 99 % coverage radius → near-disconnect"),
        ],
    ),
}


# ── Build / teardown helpers ──────────────────────────────────────────────────

def build_scenario(
    base_env,
    scenario: TrainingScenario,
    gnb_pos: np.ndarray,
    radii: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[List[int], Dict[int, str]]:
    """
    Place all UEs defined in `scenario.zones` into the live environment.

    Returns
    -------
    all_ids : List[int]
        Every UE ID added (pass to remove_scenario_ues to clean up).
    zone_map : Dict[int, str]
        Maps each UE ID → its zone tag.
    """
    n_gnbs   = len(gnb_pos)
    all_ids  = []
    zone_map = {}

    for zone in scenario.zones:
        anchor = int(zone.gnb_anchor) % n_gnbs
        cx, cy = float(gnb_pos[anchor, 0]), float(gnb_pos[anchor, 1])
        r      = float(radii[anchor]) * float(zone.radius_frac)

        for i in range(zone.n_ues):
            slice_t = zone.slices[i % len(zone.slices)]
            bit_r   = SLICE_BIT_RATE.get(slice_t, 1_000_000.0)

            # uniform-disk placement
            ang  = rng.uniform(0.0, 2.0 * math.pi)
            dist = r * math.sqrt(rng.uniform(0.0, 1.0))
            ux   = cx + dist * math.cos(ang)
            uy   = cy + dist * math.sin(ang)

            # random-walk velocity
            if zone.vmax_mps > 0.0:
                angle_v = rng.uniform(0.0, 2.0 * math.pi)
                speed   = rng.uniform(0.0, zone.vmax_mps)
                vx = speed * math.cos(angle_v)
                vy = speed * math.sin(angle_v)
            else:
                vx, vy = 0.0, 0.0

            uid = base_env.add_ue(
                x=ux, y=uy, vx=vx, vy=vy,
                slice_type=slice_t,
                bit_rate=bit_r,
            )
            ue = base_env.get_ue(uid)
            ue.sumo_id          = None
            ue.sumo_entity_type = zone.tag

            all_ids.append(uid)
            zone_map[uid] = zone.tag
            zone.ue_ids.append(uid)

    return all_ids, zone_map


def remove_scenario_ues(base_env, all_ids: List[int]) -> None:
    """Remove every UE placed by build_scenario from the live environment."""
    for uid in list(all_ids):
        ue = base_env._ues.pop(uid, None)
        if ue is None:
            continue
        gnb = (base_env._get_gnb_by_id(ue.serving_gnb)
               if ue.serving_gnb is not None else None)
        if gnb is not None:
            gnb.detach_ue(uid)
        base_env._handover_target_counter.pop(uid, None)
        base_env._last_serving_gnb.pop(uid, None)
        base_env._prev_serving_gnb.pop(uid, None)
        base_env._fading_users.pop(uid, None)
    # clear runtime ue_id lists inside zones
    for sc in SCENARIOS.values():
        for z in sc.zones:
            z.ue_ids.clear()


def describe_scenario(sc: TrainingScenario) -> str:
    lines = [
        f"{'─'*60}",
        f"  {sc.name}  (curriculum level {sc.curriculum_level})",
        f"{'─'*60}",
        f"  {sc.description}",
        f"  Episode steps : {sc.episode_steps}",
        f"  Expected modes: {', '.join(sc.expected_modes)}",
        "",
        f"  {'Zone':<22} {'UEs':>4}  {'Slices':<20}  {'r_frac':>6}  {'gNB':>4}  {'vmax':>5}",
        f"  {'----':<22} {'---':>4}  {'------':<20}  {'------':>6}  {'---':>4}  {'----':>5}",
    ]
    for z in sc.zones:
        lines.append(
            f"  {z.tag:<22} {z.n_ues:>4}  "
            f"{'/'.join(z.slices):<20}  "
            f"{z.radius_frac:>6.2f}  "
            f"{z.gnb_anchor:>4}  "
            f"{z.vmax_mps:>5.1f}"
        )
    lines.append(f"{'─'*60}")
    return "\n".join(lines)
