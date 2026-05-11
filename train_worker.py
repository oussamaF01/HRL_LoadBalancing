#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Curriculum learning trainer for the HRL worker.

Stages progress from simple to medium to complex to generalization.

Install training dependencies:
    pip install -r requirements-train.txt

Run:
    python train_worker.py

The default curriculum uses the active SUMO-backed scenarios exposed by
senario_multi_gnodeb.py.
"""

from pathlib import Path
import argparse
import csv
import json
from collections import Counter

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_schedule_fn

from scenario_creator import create_env
from senario_multi_gnodeb import scenarios
from worker_agent import DEFAULT_SLICE_SLAS, WorkerMode, WorkerReassociationEnv

ACTIVE_SUMO_SCENARIOS = list(scenarios)


# ---------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------

DEFAULT_SEED = 42
DEFAULT_SLOTS_PER_STEP = 10
DEFAULT_MAX_EPISODE_STEPS = 100
DEFAULT_MOBILITY_DT = 1.0
DEFAULT_BAD_POOL_SIZE = 20
DEFAULT_WARMUP_STEPS = 3
LOGGER_CHECK_FREQ = 1_000

TIMING_PRESETS = {
    "fast": {
        "radio_dt": 1e-2,
        "mobility_dt": 1.0,
        "radio_substeps": 100,
    },
    "realistic": {
        "radio_dt": 1e-3,
        "mobility_dt": 1.0,
        "radio_substeps": 1000,
    },
}

DEFAULT_TIMING = "fast"
DEFAULT_RADIO_DT = TIMING_PRESETS[DEFAULT_TIMING]["radio_dt"]
DEFAULT_RADIO_SUBSTEPS = TIMING_PRESETS[DEFAULT_TIMING]["radio_substeps"]

PPO_KWARGS = {
    "policy": "MlpPolicy",
    "learning_rate": 1e-4,
    "n_steps": 256,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.98,
    "gae_lambda": 0.95,
    "clip_range": 0.1,
    "ent_coef": 0.01,
    "vf_coef": 1.0,
    "target_kl": 0.01,
    "max_grad_norm": 0.5,
    "policy_kwargs": {"net_arch": [256, 256]},
    "seed": DEFAULT_SEED,
    "verbose": 1,
    "device": "cpu",
}


# ---------------------------------------------------------------------
# Curriculum definition
# ---------------------------------------------------------------------

CURRICULUM = [
    {
        "name": "stage_1_local_city_sumo_dense",
        "scenarios": ACTIVE_SUMO_SCENARIOS,
        "horizon": 15,
        "total_timesteps": 150_000,
        "promote_threshold": 0.55,
        "promote_window": 5_000,
        "min_timesteps_before_promotion": 40_000,
    },
]


SUMO_CURRICULUM = [
    {
        "name": "stage_1_sumo_local_city_dense",
        "scenarios": ACTIVE_SUMO_SCENARIOS,
        "horizon": 10,
        "total_timesteps": 100_000,
        "promote_threshold": 0.55,
        "promote_window": 5_000,
        "min_timesteps_before_promotion": 25_000,
    },
]


# ---------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------

def scenario_to_gnb_configs(scenario_dict):
    return [
        {
            "id": i,
            "x": x,
            "y": y,
            "coverage_radius": r,
            "carrier_id": c,
            "n_prbs": p,
        }
        for i, ((x, y), r, c, p) in enumerate(
            zip(
                scenario_dict["gnb_positions"],
                scenario_dict["coverage_radius"],
                scenario_dict["carrier_ids"],
                scenario_dict["max_prbs_per_gnb"],
            )
        )
    ]


def scenario_slice_types(scenario_dict):
    slice_types = []
    for slice_desc in scenario_dict.get("slices", [{"type": "eMBB", "count": 1}]):
        slice_types.extend([slice_desc["type"]] * int(slice_desc["count"]))
    return slice_types or ["eMBB"]


def _scenario_bounds(scenario_dict, margin=50.0):
    positions = np.array(scenario_dict["gnb_positions"], dtype=float)
    radii = np.array(scenario_dict["coverage_radius"], dtype=float)
    low = positions.min(axis=0) - radii.max() - float(margin)
    high = positions.max(axis=0) + radii.max() + float(margin)
    return low, high


def _is_covered(x, y, positions, radii):
    point = np.array([x, y], dtype=float)
    return bool(np.any(np.linalg.norm(positions - point, axis=1) <= radii))


def _sample_map_wide_position(rng, positions, radii, low, high, prefer_overlap=False):
    for _ in range(200):
        x = float(rng.uniform(low[0], high[0]))
        y = float(rng.uniform(low[1], high[1]))
        distances = np.linalg.norm(positions - np.array([x, y]), axis=1)
        covered_by = int(np.sum(distances <= radii))

        if prefer_overlap and covered_by >= 2:
            return x, y
        if not prefer_overlap and covered_by >= 1:
            return x, y

    gnb_index = int(rng.integers(0, len(positions)))
    cx, cy = positions[gnb_index]
    radius = float(radii[gnb_index]) * 0.85
    angle = rng.uniform(0, 2 * np.pi)
    distance = radius * np.sqrt(rng.uniform(0, 1))
    return (
        float(cx + distance * np.cos(angle)),
        float(cy + distance * np.sin(angle)),
    )


def _sample_sweep_position_and_velocity(rng, positions, radii, low, high):
    width = max(float(high[0] - low[0]), 1.0)
    height = max(float(high[1] - low[1]), 1.0)
    speed = float(rng.uniform(7.0, 18.0))

    if width >= height:
        y = float(rng.uniform(low[1], high[1]))
        if rng.random() < 0.5:
            x = float(low[0])
            vx = speed
        else:
            x = float(high[0])
            vx = -speed
        vy = float(rng.uniform(-0.25, 0.25) * speed)
    else:
        x = float(rng.uniform(low[0], high[0]))
        if rng.random() < 0.5:
            y = float(low[1])
            vy = speed
        else:
            y = float(high[1])
            vy = -speed
        vx = float(rng.uniform(-0.25, 0.25) * speed)

    if not _is_covered(x, y, positions, radii):
        x, y = _sample_map_wide_position(
            rng,
            positions,
            radii,
            low,
            high,
            prefer_overlap=True,
        )
        target = positions[int(rng.integers(0, len(positions)))]
        direction = target - np.array([x, y], dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm > 1e-9:
            vx, vy = (direction / norm * speed).tolist()

    return x, y, float(vx), float(vy)


def add_synthetic_ues(env, scenario_dict, rng):
    n_ues = int(scenario_dict.get("n_ues", 50))
    positions = np.array(scenario_dict["gnb_positions"], dtype=float)
    radii = np.array(scenario_dict["coverage_radius"], dtype=float)
    slice_types = scenario_slice_types(scenario_dict)
    distribution = str(scenario_dict.get("ue_distribution", "clustered")).lower()
    low, high = _scenario_bounds(scenario_dict)

    for i in range(n_ues):
        if distribution in {"map_wide", "wide", "uniform"}:
            x, y = _sample_map_wide_position(
                rng,
                positions,
                radii,
                low,
                high,
                prefer_overlap=(i % 3 == 0),
            )
            vx = float(rng.uniform(-8.0, 8.0))
            vy = float(rng.uniform(-8.0, 8.0))
        elif distribution in {"map_sweep", "trajectory_sweep", "sweep"}:
            x, y, vx, vy = _sample_sweep_position_and_velocity(
                rng,
                positions,
                radii,
                low,
                high,
            )
        elif distribution == "hotspot":
            if rng.random() < 0.65 and scenario_dict.get("degradation_zones"):
                zone = scenario_dict["degradation_zones"][
                    int(rng.integers(0, len(scenario_dict["degradation_zones"])))
                ]
                angle = rng.uniform(0, 2 * np.pi)
                distance = float(zone["radius"]) * 1.4 * np.sqrt(rng.uniform(0, 1))
                x = float(zone["x"] + distance * np.cos(angle))
                y = float(zone["y"] + distance * np.sin(angle))
                if not _is_covered(x, y, positions, radii):
                    x, y = _sample_map_wide_position(
                        rng,
                        positions,
                        radii,
                        low,
                        high,
                        prefer_overlap=True,
                    )
            else:
                x, y = _sample_map_wide_position(
                    rng,
                    positions,
                    radii,
                    low,
                    high,
                    prefer_overlap=True,
                )
            vx = float(rng.uniform(-5.0, 5.0))
            vy = float(rng.uniform(-5.0, 5.0))
        else:
            gnb_index = int(rng.integers(0, len(positions)))
            cx, cy = positions[gnb_index]
            radius = float(radii[gnb_index]) * 0.8

            angle = rng.uniform(0, 2 * np.pi)
            distance = radius * np.sqrt(rng.uniform(0, 1))
            x = float(cx + distance * np.cos(angle))
            y = float(cy + distance * np.sin(angle))
            vx = float(rng.uniform(-2.0, 2.0))
            vy = float(rng.uniform(-2.0, 2.0))

        env.add_ue(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            slice_type=slice_types[i % len(slice_types)],
            bit_rate=1_000_000.0,
        )


def reset_fixed_ue_population(env, scenario_dict, rng):
    if hasattr(env, "clear_ues"):
        env.clear_ues(reset_ids=True)

    add_synthetic_ues(env, scenario_dict, rng)
    env._simulate_radio_and_service()
    env._refresh_control_batch()


def make_env(
    scenario_name,
    seed=DEFAULT_SEED,
    slots_per_step=DEFAULT_SLOTS_PER_STEP,
    max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
    step_dt=DEFAULT_RADIO_DT,
    mobility_dt=DEFAULT_MOBILITY_DT,
    radio_substeps=DEFAULT_RADIO_SUBSTEPS,
):
    rng = np.random.default_rng(seed)
    sc = scenarios[scenario_name]
    use_sumo_mobility = sc.get("mobility_backend") == "sumo"

    env = create_env(
        rng=rng,
        n=1,
        multi_gnb=True,
        gnb_configs=scenario_to_gnb_configs(sc),
        slots_per_step=slots_per_step,
        handover_hysteresis=0.0,
        handover_ttt=1,
        verbose=False,
        step_dt=step_dt,
        mobility_dt=mobility_dt,
        radio_substeps=radio_substeps,
        max_episode_steps=max_episode_steps,
        reward_mode="none",
        degradation_zones=sc.get("degradation_zones", []),
        use_sumo_mobility=use_sumo_mobility,
        sumo_config_path=sc.get("sumo_config_path") or "scenario/mobility/sim.sumocfg",
        sumo_binary=sc.get("sumo_binary", "sumo"),
        sumo_auto_add_ues=bool(sc.get("sumo_auto_add_ues", True)),
        sumo_vehicle_slice_type=sc.get("sumo_vehicle_slice_type", "eMBB"),
        sumo_person_slice_type=sc.get("sumo_person_slice_type", "URLLC"),
    )

    env.reset(seed=seed)

    if use_sumo_mobility:
        if int(sc.get("n_ues", 0)) > 0:
            reset_fixed_ue_population(env, sc, rng)
            population_desc = f"{len(env.get_all_ues())} fixed UEs"
        else:
            population_desc = (
                "SUMO vehicles/persons as UEs "
                f"(auto_add={bool(sc.get('sumo_auto_add_ues', True))})"
            )
        print(
            f"[make_env] {scenario_name}: using SUMO mobility "
            f"from {sc.get('sumo_config_path')} with {population_desc}"
        )
        return env

    reset_fixed_ue_population(env, sc, rng)

    print(f"[make_env] {scenario_name}: added {len(env.get_all_ues())} UEs")
    return env


# ---------------------------------------------------------------------
# Multi-scenario worker env with bad UE selection
# ---------------------------------------------------------------------

class MultiScenarioWorkerEnv(WorkerReassociationEnv):
    """
    Curriculum worker env with env reuse + bad UE selection.

    It creates one env per scenario once.

    At each reset:
    - chooses one existing scenario env
    - resets it
    - selects a bad UE
    - selects worker mode based on the UE problem
    """

    def __init__(
        self,
        scenario_names,
        horizon=10,
        seed=42,
        slots_per_step=10,
        max_episode_steps=100,
        step_dt=DEFAULT_RADIO_DT,
        mobility_dt=DEFAULT_MOBILITY_DT,
        radio_substeps=DEFAULT_RADIO_SUBSTEPS,
        bad_pool_size=20,
        warmup_steps=3,
        mode_balance_prob=0.50,
        cache_scenarios=False,
        scenario_switch_episodes=25,
        sumo_bootstrap_steps=60,
    ):
        if not scenario_names:
            raise ValueError("scenario_names must not be empty.")

        self.scenario_names = list(scenario_names)
        self.scenario_index = {
            scenario_name: i for i, scenario_name in enumerate(self.scenario_names)
        }
        self.horizon_setting = int(horizon)
        self.seed = int(seed)
        self.slots_per_step = int(slots_per_step)
        self.max_episode_steps = int(max_episode_steps)
        self.step_dt = float(step_dt)
        self.mobility_dt = float(mobility_dt)
        self.radio_substeps = int(radio_substeps)
        self.bad_pool_size = int(bad_pool_size)
        self.warmup_steps = int(warmup_steps)
        self.mode_balance_prob = float(np.clip(mode_balance_prob, 0.0, 1.0))
        self.cache_scenarios = bool(cache_scenarios)
        self.scenario_switch_episodes = max(1, int(scenario_switch_episodes))
        self.sumo_bootstrap_steps = max(0, int(sumo_bootstrap_steps))
        self.current_task_info = {}

        self.episode_idx = 0
        self.rng = np.random.default_rng(seed)

        self.base_envs = {}

        initial_scenario = self.scenario_names[0]
        self.current_scenario_name = initial_scenario
        self.base_envs[initial_scenario] = self._make_base_env(initial_scenario)

        super().__init__(
            base_env=self.base_envs[initial_scenario],
            horizon=self.horizon_setting,
        )

    def _make_base_env(self, scenario_name):
        scenario_seed = self.seed + self.scenario_index.get(scenario_name, 0)
        return make_env(
            scenario_name=scenario_name,
            seed=scenario_seed,
            slots_per_step=self.slots_per_step,
            max_episode_steps=self.max_episode_steps,
            step_dt=self.step_dt,
            mobility_dt=self.mobility_dt,
            radio_substeps=self.radio_substeps,
        ).unwrapped

    def _get_base_env(self, scenario_name):
        if scenario_name in self.base_envs:
            return self.base_envs[scenario_name]

        if not self.cache_scenarios:
            for env in self.base_envs.values():
                env.close()
            self.base_envs.clear()

        self.base_envs[scenario_name] = self._make_base_env(scenario_name)
        return self.base_envs[scenario_name]

    def _safe_serving_load(self, ue):
        serving_gnb_id = getattr(ue, "serving_gnb", None)

        if serving_gnb_id is None:
            return 0.0

        try:
            return float(self.base_env._estimate_gnb_load(serving_gnb_id))
        except Exception:
            return 0.0

    def _slice_sla_for_ue(self, ue):
        slice_type = str(getattr(ue, "slice_type", "eMBB") or "eMBB").upper()
        return DEFAULT_SLICE_SLAS.get(slice_type, DEFAULT_SLICE_SLAS["EMBB"])

    def _alternative_candidate_gnbs(self, ue):
        serving_gnb_id = getattr(ue, "serving_gnb", None)
        candidates = self.base_env.get_candidate_gnbs(
            ue,
            top_k=self.base_env.max_candidates,
        )
        return [
            gnb for gnb in candidates
            if serving_gnb_id is None or gnb.id != serving_gnb_id
        ]

    def _has_actionable_alternative(self, ue, mode=None):
        if mode is not None and WorkerMode(int(mode)) == WorkerMode.STABILITY_PRESERVE:
            return True
        return len(self._alternative_candidate_gnbs(ue)) > 0

    def _ue_badness_score(self, ue):
        """
        Higher score = worse UE.
        """

        queue = float(getattr(ue, "queue", 0.0))
        th = float(getattr(ue, "th", 0.0))
        wait_time = float(getattr(ue, "wait_time", 0.0))
        connected = bool(getattr(ue, "connected", True))

        sinr = float(getattr(ue, "e_sinr", getattr(ue, "e_snr", 0.0)))
        if not np.isfinite(sinr):
            sinr = -100.0

        queue_score = min(queue / 100_000.0, 1.0)
        delay_score = min(wait_time / 100.0, 1.0)
        low_th_score = 1.0 / (1.0 + th / 1_000_000.0)
        low_sinr_score = max(0.0, min((10.0 - sinr) / 30.0, 1.0))
        outage_score = 0.0 if connected else 1.0
        load_score = max(0.0, min(self._safe_serving_load(ue), 1.0))

        return (
            2.0 * outage_score
            + 1.5 * low_sinr_score
            + 1.2 * queue_score
            + 1.0 * delay_score
            + 1.0 * low_th_score
            + 0.8 * load_score
        )

    def _mode_specific_badness_score(self, ue, mode):
        queue = float(getattr(ue, "queue", 0.0))
        th = float(getattr(ue, "th", 0.0))
        wait_time = float(getattr(ue, "wait_time", 0.0))
        connected = bool(getattr(ue, "connected", True))
        sla = self._slice_sla_for_ue(ue)

        sinr = float(getattr(ue, "e_sinr", getattr(ue, "e_snr", 0.0)))
        if not np.isfinite(sinr):
            sinr = -100.0

        serving_load = self._safe_serving_load(ue)
        candidate_loads = []
        for gnb in self._alternative_candidate_gnbs(ue):
            candidate_loads.append(float(self.base_env._estimate_gnb_load(gnb.id)))

        best_alt_load = min(candidate_loads) if candidate_loads else 1.0
        load_relief = max(0.0, serving_load - best_alt_load)

        if mode == WorkerMode.THROUGHPUT_REPAIR:
            th_deficit = max(0.0, sla.min_throughput_bps - th) / max(sla.min_throughput_bps, 1.0)
            return 1.5 * min(queue / max(sla.max_queue_bits, 1.0), 1.0) + 1.5 * th_deficit
        if mode == WorkerMode.LOAD_OFFLOAD:
            return 2.0 * serving_load + 2.0 * load_relief
        if mode == WorkerMode.LATENCY_PROTECT:
            delay_violation = max(0.0, wait_time - sla.max_delay_steps) / max(sla.max_delay_steps, 1.0)
            queue_violation = max(0.0, queue - sla.max_queue_bits) / max(sla.max_queue_bits, 1.0)
            return 2.0 * delay_violation + min(queue_violation, 1.0)
        if mode == WorkerMode.RELIABILITY_PROTECT:
            outage_score = 0.0 if connected else 1.0
            low_sinr_score = max(0.0, min((10.0 - sinr) / 30.0, 1.0))
            return 2.0 * outage_score + 2.0 * low_sinr_score
        if mode == WorkerMode.STABILITY_PRESERVE:
            ho_pending = 1.0 if bool(getattr(ue, "ho_pending", False)) else 0.0
            return float(connected) + (1.0 - min(wait_time / 100.0, 1.0)) - ho_pending
        return self._ue_badness_score(ue)

    def _select_bad_ue(self, mode=None):
        all_ues = self.base_env.get_all_ues()

        if not all_ues:
            raise RuntimeError(f"No UEs in {self.current_scenario_name}")

        candidate_ues = [
            ue for ue in all_ues
            if self._has_actionable_alternative(ue, mode=mode)
        ]

        ue_pool = candidate_ues if candidate_ues else all_ues

        if mode is None:
            ranked = sorted(
                ue_pool,
                key=self._ue_badness_score,
                reverse=True,
            )
        else:
            mode = WorkerMode(int(mode))
            ranked = sorted(
                ue_pool,
                key=lambda ue: self._mode_specific_badness_score(ue, mode),
                reverse=True,
            )

        top_k = min(self.bad_pool_size, len(ranked))
        selected = ranked[int(self.rng.integers(0, top_k))]

        return selected

    def _select_training_mode(self, ue=None):
        if self.rng.random() < self.mode_balance_prob:
            # Cycle through modes to avoid starving rare objectives during worker pretraining.
            return int(WorkerMode((self.episode_idx - 1) % len(WorkerMode)))

        if ue is None:
            ue = self._select_bad_ue()
        return self._select_mode_for_bad_ue(ue)

    def _select_mode_for_bad_ue(self, ue):
        queue = float(getattr(ue, "queue", 0.0))
        th = float(getattr(ue, "th", 0.0))
        wait_time = float(getattr(ue, "wait_time", 0.0))
        connected = bool(getattr(ue, "connected", True))
        sla = self._slice_sla_for_ue(ue)

        sinr = float(getattr(ue, "e_sinr", getattr(ue, "e_snr", 0.0)))
        if not np.isfinite(sinr):
            sinr = -100.0

        serving_load = self._safe_serving_load(ue)

        if not connected or sinr < 0.0:
            return int(WorkerMode.RELIABILITY_PROTECT)

        if serving_load > 0.85:
            return int(WorkerMode.LOAD_OFFLOAD)

        if wait_time > sla.max_delay_steps or queue > sla.max_queue_bits:
            return int(WorkerMode.LATENCY_PROTECT)

        if th < sla.min_throughput_bps:
            return int(WorkerMode.THROUGHPUT_REPAIR)

        return int(WorkerMode.STABILITY_PRESERVE)

    def _reset_episode_population(self, scenario_name, episode_seed):
        scenario = scenarios[scenario_name]
        if scenario.get("mobility_backend") == "sumo" and int(scenario.get("n_ues", 0)) <= 0:
            return

        scenario_offset = self.scenario_index.get(scenario_name, 0) + 1
        population_rng = np.random.default_rng(
            int(episode_seed) + 10_000 * scenario_offset
        )
        reset_fixed_ue_population(self.base_env, scenario, population_rng)

    def _inject_fallback_training_population(self, scenario_name, episode_seed):
        scenario = dict(scenarios[scenario_name])
        scenario["n_ues"] = max(int(scenario.get("n_ues", 0)), 40)
        scenario["ue_distribution"] = scenario.get("ue_distribution") or "map_wide"

        scenario_offset = self.scenario_index.get(scenario_name, 0) + 1
        population_rng = np.random.default_rng(
            int(episode_seed) + 50_000 * scenario_offset
        )
        reset_fixed_ue_population(self.base_env, scenario, population_rng)
        print(
            f"[worker reset] {scenario_name}: SUMO had no active UEs after "
            f"{self.sumo_bootstrap_steps} bootstrap steps; injected "
            f"{len(self.base_env.get_all_ues())} synthetic training UEs."
        )

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.episode_idx += 1
        episode_seed = int(seed) if seed is not None else self.seed + self.episode_idx

        if self.episode_idx == 1:
            scenario_name = self.current_scenario_name
        elif (self.episode_idx - 1) % self.scenario_switch_episodes == 0:
            scenario_name = str(self.rng.choice(self.scenario_names))
        else:
            scenario_name = self.current_scenario_name

        self.current_scenario_name = scenario_name
        self.base_env = self._get_base_env(scenario_name)

        self.base_env.reset(seed=episode_seed)
        self._reset_episode_population(scenario_name, episode_seed)

        for _ in range(self.warmup_steps):
            dummy_action = self.base_env.action_space.sample()
            _, _, terminated, truncated, _ = self.base_env.step(dummy_action)

            if terminated or truncated:
                self.base_env.reset(seed=episode_seed)
                self._reset_episode_population(scenario_name, episode_seed)

        if not self.base_env.get_all_ues() and scenarios[scenario_name].get("mobility_backend") == "sumo":
            for _ in range(self.sumo_bootstrap_steps):
                dummy_action = self.base_env.action_space.sample()
                _, _, terminated, truncated, _ = self.base_env.step(dummy_action)
                if self.base_env.get_all_ues():
                    break
                if terminated or truncated:
                    self.base_env.reset(seed=episode_seed)

        if not self.base_env.get_all_ues():
            self._inject_fallback_training_population(scenario_name, episode_seed)

        mode = self._select_training_mode()
        ue = self._select_bad_ue(mode=mode)

        self.set_task(ue.id, mode)

        obs, info = WorkerReassociationEnv.reset(
            self,
            seed=episode_seed,
            options=options,
        )

        self.current_task_info = {
            "scenario_name": self.current_scenario_name,
            "worker_ue_id": ue.id,
            "worker_mode": WorkerMode(mode).name,
            "ue_badness_score": self._ue_badness_score(ue),
            "worker_ue_x": float(getattr(ue, "x", 0.0)),
            "worker_ue_y": float(getattr(ue, "y", 0.0)),
            "worker_ue_slice": getattr(ue, "slice_type", None),
            "worker_ue_serving_gnb": getattr(ue, "serving_gnb", None),
        }

        info.update(self.current_task_info)

        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info.update(self.current_task_info)
        return obs, reward, terminated, truncated, info

    def _feasibility_key(self, ue_id):
        return (self.current_scenario_name, int(ue_id))

    def close(self):
        for env in self.base_envs.values():
            env.close()
        super().close()


# ---------------------------------------------------------------------
# Promotion callback
# ---------------------------------------------------------------------

class EarlyPromotionCallback(BaseCallback):
    """
    Checks rolling success_rate.
    Stops training when threshold is met.
    """

    def __init__(
        self,
        threshold,
        window,
        check_freq=1_000,
        min_timesteps=0,
        verbose=1,
    ):
        super().__init__(verbose)
        self.threshold = threshold
        self.window = max(1, int(window))
        self.check_freq = int(check_freq)
        self.min_timesteps = max(0, int(min_timesteps))

        self.should_promote = False
        self._recent_primary_codes = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])

        for info in infos:
            code = info.get("primary_code")
            if code is not None:
                self._recent_primary_codes.append(code)

        history_limit = max(self.window, 2_000)
        if len(self._recent_primary_codes) > history_limit:
            self._recent_primary_codes = self._recent_primary_codes[-history_limit:]

        if self.num_timesteps % self.check_freq == 0:
            self._check_promote()

            if self.should_promote:
                return False

        return True

    def _check_promote(self):
        if self.threshold is None:
            return

        if self.num_timesteps < self.min_timesteps:
            if self.verbose:
                print(
                    f"  [promote check] step={self.num_timesteps} "
                    f"waiting for min_timesteps={self.min_timesteps}"
                )
            return

        if not self._recent_primary_codes:
            return

        recent = self._recent_primary_codes[-self.window:]

        if len(recent) < 50:
            return

        success_rate = sum(c == "SUCCESS" for c in recent) / len(recent)

        if self.verbose:
            print(
                f"  [promote check] step={self.num_timesteps} "
                f"success_rate={success_rate:.2%} "
                f"threshold={self.threshold:.2%} "
                f"window={len(recent)}"
            )

        if success_rate >= self.threshold:
            print(
                f"\n  Promotion threshold met "
                f"({success_rate:.2%} >= {self.threshold:.2%}). "
                f"Advancing to next stage.\n"
            )
            self.should_promote = True


# ---------------------------------------------------------------------
# Per-stage logger
# ---------------------------------------------------------------------

class StageLogger(BaseCallback):
    def __init__(self, stage_name, log_dir, check_freq=1_000, verbose=1):
        super().__init__(verbose)

        self.stage_name = stage_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.check_freq = int(check_freq)

        self.steps = []
        self.mean_rewards = []
        self.ppo_mean_rewards = []
        self.success_rates = []
        self.controllable_success_rates = []
        self._recent_rewards = []
        self._recent_events = []
        self._recent_terminal_rewards = []
        self._recent_episode_shaping_returns = []

        self.csv_path = self.log_dir / f"{stage_name}_log.csv"
        self.ppo_rewards_csv_path = self.log_dir / f"{stage_name}_ppo_mean_rewards.csv"
        self.events_csv_path = self.log_dir / f"{stage_name}_terminal_events.csv"

    def _on_training_start(self):
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "step",
                "terminal_events",
                "mean_reward",
                "ppo_ep_rew_mean",
                "success_rate",
                "controllable_success_rate",
                "policy_failure_rate",
                "env_failure_rate",
                "mean_terminal_reward",
                "mean_episode_shaping_return",
                "reason_counts",
                "mode_counts",
                "success_by_mode",
                "controllable_success_by_mode",
                "reason_by_mode",
            ])

        with open(self.ppo_rewards_csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "step",
                "stage",
                "ppo_ep_rew_mean",
                "mean_step_reward",
                "episodes_in_buffer",
            ])

        with open(self.events_csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "step",
                "stage",
                "scenario",
                "mode",
                "ue_id",
                "primary_code",
                "modifier_code",
                "reward",
                "terminal_reward",
                "episode_shaping_return",
                "feasibility_hint",
                "ue_badness_score",
                "ue_x",
                "ue_y",
                "ue_slice",
                "ue_serving_gnb",
                "slice_qoe_before",
                "slice_qoe_after",
                "slice_violation_penalty",
            ])

    def _on_step(self) -> bool:
        for r in self.locals.get("rewards", []):
            self._recent_rewards.append(float(r))

        for info in self.locals.get("infos", []):
            code = info.get("primary_code")
            if code:
                event = {
                    "step": int(self.num_timesteps),
                    "stage": self.stage_name,
                    "scenario": info.get("scenario_name"),
                    "mode": info.get("worker_mode") or info.get("mode"),
                    "ue_id": info.get("worker_ue_id", info.get("ue_id")),
                    "primary_code": code,
                    "modifier_code": info.get("modifier_code"),
                    "reward": float(info.get("reward", 0.0)) if "reward" in info else None,
                    "terminal_reward": float(info.get("terminal_reward", 0.0)),
                    "episode_shaping_return": float(info.get("episode_shaping_return", 0.0)),
                    "feasibility_hint": info.get("feasibility_hint"),
                    "ue_badness_score": info.get("ue_badness_score"),
                    "ue_x": info.get("worker_ue_x"),
                    "ue_y": info.get("worker_ue_y"),
                    "ue_slice": info.get("worker_ue_slice"),
                    "ue_serving_gnb": info.get("worker_ue_serving_gnb"),
                    "slice_qoe_before": info.get("slice_qoe_before"),
                    "slice_qoe_after": info.get("slice_qoe_after"),
                    "slice_violation_penalty": info.get("slice_violation_penalty"),
                }
                self._recent_events.append(event)
            if "terminal_reward" in info:
                self._recent_terminal_rewards.append(float(info["terminal_reward"]))
            if "episode_shaping_return" in info:
                self._recent_episode_shaping_returns.append(
                    float(info["episode_shaping_return"])
                )

        if self.num_timesteps % self.check_freq == 0:
            self._flush()

        return True

    def _flush(self):
        mean_r = float(np.mean(self._recent_rewards)) if self._recent_rewards else 0.0
        ppo_ep_rewards = [
            float(ep_info["r"])
            for ep_info in self.model.ep_info_buffer
            if "r" in ep_info
        ]
        ppo_ep_rew_mean = (
            float(np.mean(ppo_ep_rewards))
            if ppo_ep_rewards else 0.0
        )

        codes = [event["primary_code"] for event in self._recent_events]
        modes = [event["mode"] for event in self._recent_events]
        n = max(len(codes), 1)
        sr = sum(c == "SUCCESS" for c in codes) / n
        controllable = [c for c in codes if self._is_controllable_code(c)]
        controllable_sr = (
            sum(c == "SUCCESS" for c in controllable) / len(controllable)
            if controllable else 0.0
        )
        policy_failure_rate = sum(c.startswith("POLICY_") for c in codes) / n
        env_failure_rate = sum(c.startswith("ENV_") for c in codes) / n
        mean_terminal = (
            float(np.mean(self._recent_terminal_rewards))
            if self._recent_terminal_rewards else 0.0
        )
        mean_shaping = (
            float(np.mean(self._recent_episode_shaping_returns))
            if self._recent_episode_shaping_returns else 0.0
        )
        reason_counts = dict(Counter(codes))
        mode_counts = dict(Counter(modes))
        success_by_mode = self._rate_by_mode(success_only=True)
        controllable_by_mode = self._rate_by_mode(success_only=False)
        reason_by_mode = self._reason_counts_by_mode()

        self.steps.append(self.num_timesteps)
        self.mean_rewards.append(mean_r)
        self.ppo_mean_rewards.append(ppo_ep_rew_mean)
        self.success_rates.append(sr)
        self.controllable_success_rates.append(controllable_sr)

        print(
            f"[{self.stage_name}|step {self.num_timesteps}] "
            f"reward={mean_r:.4f} "
            f"ppo_ep_rew_mean={ppo_ep_rew_mean:.4f} "
            f"terminal={mean_terminal:.4f} "
            f"shaping_ep={mean_shaping:.4f} "
            f"success={sr:.2%} "
            f"ctrl_success={controllable_sr:.2%} "
            f"policy_fail={policy_failure_rate:.2%} "
            f"env_fail={env_failure_rate:.2%} "
            f"{reason_counts}"
        )

        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                self.num_timesteps,
                len(self._recent_events),
                mean_r,
                ppo_ep_rew_mean,
                sr,
                controllable_sr,
                policy_failure_rate,
                env_failure_rate,
                mean_terminal,
                mean_shaping,
                json.dumps(reason_counts, sort_keys=True),
                json.dumps(mode_counts, sort_keys=True),
                json.dumps(success_by_mode, sort_keys=True),
                json.dumps(controllable_by_mode, sort_keys=True),
                json.dumps(reason_by_mode, sort_keys=True),
            ])

        with open(self.ppo_rewards_csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                self.num_timesteps,
                self.stage_name,
                ppo_ep_rew_mean,
                mean_r,
                len(ppo_ep_rewards),
            ])

        with open(self.events_csv_path, "a", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "step",
                    "stage",
                    "scenario",
                    "mode",
                    "ue_id",
                    "primary_code",
                    "modifier_code",
                    "reward",
                    "terminal_reward",
                    "episode_shaping_return",
                    "feasibility_hint",
                    "ue_badness_score",
                    "ue_x",
                    "ue_y",
                    "ue_slice",
                    "ue_serving_gnb",
                    "slice_qoe_before",
                    "slice_qoe_after",
                    "slice_violation_penalty",
                ],
            )
            writer.writerows(self._recent_events)

        self._recent_rewards.clear()
        self._recent_events.clear()
        self._recent_terminal_rewards.clear()
        self._recent_episode_shaping_returns.clear()

    @staticmethod
    def _is_controllable_code(code):
        return code == "SUCCESS" or str(code).startswith("POLICY_")

    def _rate_by_mode(self, success_only):
        out = {}
        modes = sorted({event["mode"] for event in self._recent_events}, key=str)

        for mode in modes:
            events = [event for event in self._recent_events if event["mode"] == mode]
            if success_only:
                denom = len(events)
            else:
                events = [
                    event for event in events
                    if self._is_controllable_code(event["primary_code"])
                ]
                denom = len(events)

            if denom == 0:
                out[str(mode)] = None
                continue

            successes = sum(event["primary_code"] == "SUCCESS" for event in events)
            out[str(mode)] = successes / denom

        return out

    def _reason_counts_by_mode(self):
        out = {}
        modes = sorted({event["mode"] for event in self._recent_events}, key=str)

        for mode in modes:
            codes = [
                event["primary_code"]
                for event in self._recent_events
                if event["mode"] == mode
            ]
            out[str(mode)] = dict(Counter(codes))

        return out

    def _on_training_end(self):
        if self._recent_rewards or self._recent_events:
            self._flush()
        self._save_plots()

    def _save_plots(self):
        if not self.steps:
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

        ax1.plot(self.steps, self.mean_rewards)
        if self.ppo_mean_rewards:
            ax1.plot(self.steps, self.ppo_mean_rewards, label="PPO episode reward mean")
            ax1.legend()
        ax1.set_title(f"{self.stage_name} - mean reward")
        ax1.set_xlabel("steps")
        ax1.set_ylabel("reward")
        ax1.grid(True)

        ax2.plot(self.steps, self.success_rates)
        if self.controllable_success_rates:
            ax2.plot(
                self.steps,
                self.controllable_success_rates,
                label="controllable success",
            )
        ax2.axhline(
            0.55,
            linestyle="--",
            linewidth=0.8,
            label="default promote threshold",
        )
        ax2.set_title(f"{self.stage_name} - success rate")
        ax2.set_xlabel("steps")
        ax2.set_ylabel("rate")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()

        out_path = self.log_dir / f"{self.stage_name}_curves.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        print(f"  Saved plot -> {out_path}")


# ---------------------------------------------------------------------
# Main curriculum loop
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train the HRL worker.")
    parser.add_argument(
        "--curriculum",
        choices=["synthetic", "sumo"],
        default="synthetic",
        help="Use the larger synthetic map-sweep curriculum by default; SUMO is available for road-constrained checks.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small smoke-training budget for checking the pipeline.",
    )
    parser.add_argument(
        "--timing",
        choices=sorted(TIMING_PRESETS),
        default=DEFAULT_TIMING,
        help="fast is for training; realistic uses 1000 one-ms radio ticks per SUMO second.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    curriculum = SUMO_CURRICULUM if args.curriculum == "sumo" else CURRICULUM
    timing = TIMING_PRESETS[args.timing]
    radio_dt = float(timing["radio_dt"])
    mobility_dt = float(timing["mobility_dt"])
    radio_substeps = int(timing["radio_substeps"])

    print(f"Selected curriculum: {args.curriculum}")
    print(
        "Selected timing: "
        f"{args.timing} "
        f"(radio_dt={radio_dt}, mobility_dt={mobility_dt}, "
        f"radio_substeps={radio_substeps})"
    )

    if args.quick:
        curriculum = [
            {
                **stage,
                "total_timesteps": min(int(stage["total_timesteps"]), 2_000),
                "promote_threshold": None,
                "min_timesteps_before_promotion": 0,
            }
            for stage in curriculum[:1]
        ]

    save_dir = Path("models_hrl")
    log_dir = Path("logs_hrl")

    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    for stage in curriculum:
        for name in stage["scenarios"]:
            if name not in scenarios:
                raise KeyError(f"Unknown scenario: '{name}'")

    model = None

    for stage_idx, stage in enumerate(curriculum):
        print(f"\n{'=' * 60}")
        print(f"  STAGE {stage_idx + 1}: {stage['name']}")
        print(f"  Scenarios : {stage['scenarios']}")
        print(f"  Horizon   : {stage['horizon']}")
        print(f"  Budget    : {stage['total_timesteps']:,} steps")
        print(f"{'=' * 60}\n")

        worker_env = Monitor(
            MultiScenarioWorkerEnv(
                scenario_names=stage["scenarios"],
                horizon=stage["horizon"],
                seed=DEFAULT_SEED + stage_idx * 100,
                slots_per_step=DEFAULT_SLOTS_PER_STEP,
                max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
                step_dt=radio_dt,
                mobility_dt=mobility_dt,
                radio_substeps=radio_substeps,
                bad_pool_size=DEFAULT_BAD_POOL_SIZE,
                warmup_steps=DEFAULT_WARMUP_STEPS,
            )
        )

        if model is None:
            model = PPO(
                env=worker_env,
                **PPO_KWARGS,
            )
        else:
            model.set_env(worker_env)

            new_lr = float(PPO_KWARGS["learning_rate"]) * (0.7 ** stage_idx)
            model.learning_rate = new_lr
            model.lr_schedule = get_schedule_fn(new_lr)

            print(f"  Learning rate adjusted to {new_lr:.2e}")

        callbacks = [
            StageLogger(
                stage_name=stage["name"],
                log_dir=log_dir / stage["name"],
                check_freq=LOGGER_CHECK_FREQ,
            )
        ]

        promote_cb = None

        if stage["promote_threshold"] is not None:
            promote_cb = EarlyPromotionCallback(
                threshold=stage["promote_threshold"],
                window=stage["promote_window"],
                check_freq=LOGGER_CHECK_FREQ,
                min_timesteps=stage.get("min_timesteps_before_promotion", 0),
                verbose=1,
            )
            callbacks.append(promote_cb)

        model.learn(
            total_timesteps=stage["total_timesteps"],
            callback=callbacks,
            reset_num_timesteps=False,
        )

        ckpt_path = save_dir / f"worker_{stage['name']}"
        model.save(ckpt_path)

        print(f"\n  Checkpoint saved -> {ckpt_path}")

        if promote_cb is not None and promote_cb.should_promote:
            print(f"  Early promotion from {stage['name']}.")
        elif stage["promote_threshold"] is not None:
            print(
                f"  Stage completed on budget "
                f"(threshold not met - continuing anyway)."
            )

    final_path = save_dir / "worker_curriculum_final"
    model.save(final_path)

    print(f"\nFinal model saved -> {final_path}")

    print("\n-- Quick evaluation --")

    all_scenarios = list({
        s for stage in curriculum for s in stage["scenarios"]
    })

    eval_env = Monitor(
        MultiScenarioWorkerEnv(
            scenario_names=all_scenarios,
            horizon=20,
            seed=999,
            step_dt=radio_dt,
            mobility_dt=mobility_dt,
            radio_substeps=radio_substeps,
            bad_pool_size=DEFAULT_BAD_POOL_SIZE,
            warmup_steps=DEFAULT_WARMUP_STEPS,
        )
    )

    obs, info = eval_env.reset(seed=999)

    results = []

    for k in range(30):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)

        results.append({
            "scenario": info.get("scenario_name"),
            "reward": round(float(reward), 4),
            "reason": info.get("primary_code"),
            "mode": info.get("worker_mode"),
            "ue_badness_score": info.get("ue_badness_score"),
        })

        if terminated or truncated:
            obs, info = eval_env.reset(seed=999 + k)

    successes = sum(1 for r in results if r["reason"] == "SUCCESS")

    print(
        f"Eval success rate: {successes}/{len(results)} = "
        f"{successes / len(results):.2%}"
    )

    for r in results:
        print(
            f"  {str(r['scenario']):<35} "
            f"reward={r['reward']:>7} "
            f"reason={str(r['reason']):<20} "
            f"mode={str(r['mode']):<25} "
            f"badness={r['ue_badness_score']}"
        )


if __name__ == "__main__":
    main()
