"""
WorkerTrainingEnv — Gymnasium wrapper for PPO training of the HRL worker.

Time-span model
───────────────
  slot_length  = 1e-3 s   → 1 LTE radio slot
  slots_per_step = 1      → 1 radio slot per sim step
  mobility_dt  = 1.0 s    → UE position updated by vx/vy × 1 s per step
  radio_substeps = 1

  One training step  = 1 radio slot (1 ms)
                     + 1 s UE mobility update

  EWMA throughput : converges after ~50 steps  (α = window parameter)
  URLLC delay SLA : 5 ms = 5 radio slots = 5 steps
  eMBB delay SLA  : 50 ms = 50 steps
  Episode length  : 200 steps = 200 ms radio / 200 s mobility

  The heuristic selects a new UE group at EVERY step. The worker
  makes ONE reassociation decision per step, which is evaluated
  after the next radio slot completes.

Episode structure
─────────────────
  reset()  → env.reset() → place scenario UEs → first manager.select()
               → worker.reset() → initial obs

  step(a)  → worker.step(a)      # execute HOs + advance 1 radio slot
           → manager.select()    # re-score all UEs
           → worker.set_task()   # bind next group
           → worker.reset()      # build new obs (no time advance)
           → return obs, reward, terminated, truncated, info

  done (truncated=True) after episode_steps steps.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Union

import gymnasium as gym
import numpy as np

from training_scenarios import SCENARIOS, build_scenario, remove_scenario_ues
from worker_env import WorkerEnv, WorkerMode
from heuristic_manager import HeuristicManager


# ── Multi-scenario mode keys ──────────────────────────────────────────────────
CURRICULUM_STAGES: List[List[str]] = [
    ["load_imbalance"],
    ["load_imbalance", "cell_edge"],
    ["load_imbalance", "cell_edge", "coverage_boundary"],
    ["load_imbalance", "cell_edge", "coverage_boundary", "full_stress"],
]
# switch curriculum stage every N episodes
CURRICULUM_STAGE_EPISODES = 500


class WorkerTrainingEnv(gym.Env):
    """
    Single-environment PPO training wrapper for the HRL worker.

    Parameters
    ----------
    city, profile : str
        City scenario and time-of-day profile.
    sc_key : str or list
        Scenario key (e.g. "full_stress") or list of keys for random
        multi-scenario sampling.  Use "curriculum" for stage-based progression.
    episode_steps : int
        Number of simulation steps per training episode.
    seed : int
        Master seed.  Each episode uses seed + episode_index * 997.
    group_size : int
        Number of UEs in the worker's group (K).
    max_cands : int
        Maximum candidate gNBs per UE (alternatives, excluding serving).
    w_ho : float
        Handover penalty weight passed to WorkerEnv.
    w_overload : float
        Overload penalty weight passed to WorkerEnv.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        city: str = "muncgin_city",
        profile: str = "midday",
        sc_key: Union[str, List[str]] = "full_stress",
        episode_steps: int = 200,
        seed: int = 42,
        group_size: int = 5,
        max_cands: int = 3,
        w_ho: float = 0.1,
        w_overload: float = 0.5,
    ):
        super().__init__()

        self.city         = city
        self.profile      = profile
        self._sc_key_arg  = sc_key
        self.episode_steps = int(episode_steps)
        self.seed         = int(seed)
        self.group_size   = int(group_size)
        self.max_cands    = int(max_cands)
        self.w_ho         = float(w_ho)
        self.w_overload   = float(w_overload)

        self._ep_idx     = 0     # episode counter
        self._step_idx   = 0     # step within current episode
        self._fixed_ids: List[int] = []

        # ── build base environment ────────────────────────────────────────
        self._base_env, self._gnb_pos, self._radii = _make_base_env(
            city=city, profile=profile, seed=seed,
            episode_steps=episode_steps + 5,
            group_size=group_size,
        )

        # ── worker + heuristic manager ────────────────────────────────────
        self._worker = WorkerEnv(
            self._base_env,
            group_size=group_size,
            max_candidates=max_cands,
            w_ho=w_ho,
            w_overload=w_overload,
        )
        self._manager = HeuristicManager(self._base_env, group_size=group_size)

        # spaces mirror WorkerEnv
        self.observation_space = copy.deepcopy(self._worker.observation_space)
        self.action_space      = copy.deepcopy(self._worker.action_space)

    # ──────────────────────────────────────────────────────────────────────────
    # Gymnasium API
    # ──────────────────────────────────────────────────────────────────────────

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        super().reset(seed=seed)

        # remove UEs from previous episode
        if self._fixed_ids:
            remove_scenario_ues(self._base_env, self._fixed_ids)
            self._fixed_ids = []

        ep_seed = self.seed + self._ep_idx * 997
        self._base_env.reset(seed=ep_seed)          # reset radio state

        # choose scenario for this episode
        sc_key = self._pick_scenario()

        # place UEs
        ep_rng = np.random.default_rng(ep_seed)
        sc     = SCENARIOS[sc_key]
        self._fixed_ids, _ = build_scenario(
            self._base_env, sc, self._gnb_pos, self._radii, ep_rng
        )

        self._step_idx = 0
        self._ep_idx  += 1
        self._base_env.handover_events.clear()

        # first heuristic selection → initial obs
        ue_ids, mode = self._manager.select()
        self._worker.set_task(ue_ids, mode)
        obs, info = self._worker.reset()

        info.update({
            "ep_idx"     : self._ep_idx,
            "scenario"   : sc_key,
            "sim_step"   : 0,
            "n_ues"      : len(self._base_env.get_all_ues()),
        })
        return obs, info

    def step(self, action):
        # ── 1. execute handovers + advance 1 radio slot ───────────────────
        obs_w, reward, _, _, step_info = self._worker.step(action)
        self._step_idx += 1

        # ── 2. heuristic re-selects for NEXT obs ──────────────────────────
        ue_ids, mode = self._manager.select()
        self._worker.set_task(ue_ids, mode)
        obs, _ = self._worker.reset()   # build obs only, no time advance

        truncated  = (self._step_idx >= self.episode_steps)
        terminated = False

        # ── 3. build info dict ────────────────────────────────────────────
        n_ues   = len(self._base_env.get_all_ues())
        n_conn  = sum(1 for u in self._base_env.get_all_ues()
                      if getattr(u, "connected", False))
        info = {
            "ep_idx"          : self._ep_idx,
            "sim_step"        : self._step_idx,
            "mode"            : mode.name,
            "n_handovers"     : int(step_info.get("n_handovers", 0)),
            "overload_penalty": float(step_info.get("overload_penalty", 0.0)),
            "n_ues"           : n_ues,
            "n_connected"     : n_conn,
        }
        return obs, float(reward), terminated, truncated, info

    def close(self):
        if self._fixed_ids:
            remove_scenario_ues(self._base_env, self._fixed_ids)
        try:
            self._base_env.close()
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────────────────────────────────────

    def _pick_scenario(self) -> str:
        arg = self._sc_key_arg

        if isinstance(arg, list):
            rng = np.random.default_rng(self.seed + self._ep_idx * 13)
            return str(rng.choice(arg))

        if arg == "curriculum":
            stage = min(
                self._ep_idx // CURRICULUM_STAGE_EPISODES,
                len(CURRICULUM_STAGES) - 1,
            )
            pool = CURRICULUM_STAGES[stage]
            rng  = np.random.default_rng(self.seed + self._ep_idx * 13)
            key  = str(rng.choice(pool))
            return key

        if arg == "all":
            keys = list(SCENARIOS.keys())
            rng  = np.random.default_rng(self.seed + self._ep_idx * 13)
            return str(rng.choice(keys))

        return str(arg)


# ── Factory ───────────────────────────────────────────────────────────────────

# Mini 3-gNB synthetic topology (triangle with heavy overlap, no city file).
#
# Geometry: gNBs 400 m apart, radius 400 m → ~400 m overlap zone between any pair.
#   gNB-0 (400,400): overload target — all core UEs can reach gNB-1 and gNB-2
#   gNB-1 (800,400): light-load neighbour (400 m east of gNB-0)
#   gNB-2 (600,700): light-load neighbour (360 m south-east of gNB-0)
#
# A UE at 15 % radius from gNB-0 (60 m) is only 340 m from gNB-1 and 319 m from
# gNB-2 — well inside their 400 m coverage — so handover alternatives always exist.
_MINI_GNB_CFGS = [
    {"id": 0, "x": 400.0, "y": 400.0, "coverage_radius": 400.0, "carrier_id": 1, "n_prbs": 100},
    {"id": 1, "x": 800.0, "y": 400.0, "coverage_radius": 400.0, "carrier_id": 2, "n_prbs": 100},
    {"id": 2, "x": 600.0, "y": 700.0, "coverage_radius": 400.0, "carrier_id": 3, "n_prbs": 100},
]
_MINI_GNB_POS = np.array([[400.0, 400.0], [800.0, 400.0], [600.0, 700.0]])
_MINI_RADII   = np.array([400.0, 400.0, 400.0])


def _make_mini_env(seed, episode_steps, group_size):
    """3-gNB synthetic environment — no city file, fast steps."""
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from scenario_creator import create_multignb_env

    base_env = create_multignb_env(
        rng               = np.random.default_rng(seed),
        n                 = 0,
        slots_per_step    = 1,
        gnb_configs       = _MINI_GNB_CFGS,
        max_episode_steps = episode_steps,
        step_dt           = 1e-3,
        mobility_dt       = 1.0,
        radio_substeps    = 1,
        reward_mode       = "none",
        control_top_k     = group_size,
        use_sumo_mobility = False,
    ).unwrapped

    return base_env, _MINI_GNB_POS, _MINI_RADII


def _make_base_env(city, profile, seed, episode_steps, group_size):
    """Create the underlying MultiGNBWrapper (no SUMO, no UEs)."""
    if city == "mini":
        return _make_mini_env(seed, episode_steps, group_size)

    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).parent))

    from senario_sumo import load_local_city_scenario, prepare_local_city
    from scenario_creator import create_multignb_env

    scenario_dir = Path(f"scenario/mobility/{city}_{profile}")
    if not (scenario_dir / "gnb_layout.json").exists():
        prepare_local_city(city=city, profile=profile, seed=seed, pedestrians=True)

    meta    = load_local_city_scenario(city, profile)
    gnb_pos = np.asarray(meta["gnb_positions"], dtype=float)
    radii   = np.asarray(meta["coverage_radius"], dtype=float)

    gnb_cfgs = [
        {
            "id"              : i,
            "x"               : float(gnb_pos[i, 0]),
            "y"               : float(gnb_pos[i, 1]),
            "coverage_radius" : float(radii[i]),
            "carrier_id"      : int(meta["carrier_ids"][i]),
            "n_prbs"          : int(meta["max_prbs_per_gnb"][i]),
        }
        for i in range(len(gnb_pos))
    ]

    base_env = create_multignb_env(
        rng               = np.random.default_rng(seed),
        n                 = 0,
        slots_per_step    = 1,
        gnb_configs       = gnb_cfgs,
        max_episode_steps = episode_steps,
        step_dt           = 1e-3,       # 1 ms per radio slot
        mobility_dt       = 1.0,        # 1 s per step for position update
        radio_substeps    = 1,
        reward_mode       = "none",
        control_top_k     = group_size,
        use_sumo_mobility = False,
    ).unwrapped

    return base_env, gnb_pos, radii
