#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Low-level HRL worker for slice-aware UE reassociation.

This file wraps the existing MultiGNBWrapper as a worker-level Gymnasium env.
The manager chooses (ue_id, mode); the worker chooses one action:
    0 = stay on current serving gNB
    1 = candidate 1
    2 = candidate 2
    3 = candidate 3

The wrapper also provides post-hoc diagnostics:
SUCCESS, ENV_NO_CANDIDATE, ENV_ALL_OVERLOADED, ENV_MODE_UNREACHABLE,
POLICY_TIMEOUT, POLICY_OSCILLATION, plus optional PARTIAL_SUCCESS.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Hashable, List, Optional, Tuple

import gymnasium as gym
import numpy as np


class WorkerMode(IntEnum):
    THROUGHPUT_REPAIR = 0
    LOAD_OFFLOAD = 1
    LATENCY_PROTECT = 2
    CONNECTIVITY_RESTORE = 3
    RELIABILITY_PROTECT = 3
    STABILITY_PRESERVE = 4


MODE_NAMES = {
    WorkerMode.THROUGHPUT_REPAIR: "throughput-repair",
    WorkerMode.LOAD_OFFLOAD: "load-offload",
    WorkerMode.LATENCY_PROTECT: "latency-protect",
    WorkerMode.CONNECTIVITY_RESTORE: "connectivity-restore",
    WorkerMode.STABILITY_PRESERVE: "stability-preserve",
}

MANAGER_WORKER_MODES = [
    WorkerMode.THROUGHPUT_REPAIR,
    WorkerMode.LATENCY_PROTECT,
    WorkerMode.CONNECTIVITY_RESTORE,
    WorkerMode.LOAD_OFFLOAD,
]


PRIMARY_CODES = [
    "SUCCESS",
    "ENV_NO_CANDIDATE",
    "ENV_ALL_OVERLOADED",
    "ENV_MODE_UNREACHABLE",
    "POLICY_TIMEOUT",
    "POLICY_OSCILLATION",
]

REASON_EMBEDDING_NAMES = PRIMARY_CODES + ["PARTIAL_SUCCESS"]


@dataclass
class WorkerThresholds:
    throughput_bits: float = 500.0          # required positive delta in transmitted bits/step
    load_drop: float = 0.05                 # required serving load decrease
    latency_drop_steps: float = 2.0         # required wait_time decrease
    sinr_gain_db: float = 1.0               # required SINR improvement
    partial_fraction: float = 0.50          # partial success threshold = this * full threshold


@dataclass
class WorkerRewardWeights:
    throughput: float = 0.05
    sinr: float = 0.02
    delay: float = 0.05
    handover: float = 0.05
    outage: float = 0.50
    mode_progress: float = 1.0
    mode_bonus: float = 0.50
    success_bonus: float = 5.0
    partial_bonus: float = 1.0
    policy_timeout_penalty: float = 2.0
    policy_oscillation_penalty: float = 3.0
    slice_utility: float = 2.0
    slice_violation: float = 2.5


@dataclass(frozen=True)
class SliceSLA:
    min_throughput_bps: float
    max_delay_steps: float
    min_sinr_db: float
    max_queue_bits: float


DEFAULT_SLICE_SLAS = {
    "EMBB": SliceSLA(
        min_throughput_bps=1_000_000.0,
        max_delay_steps=50.0,
        min_sinr_db=0.0,
        max_queue_bits=1_000_000.0,
    ),
    "URLLC": SliceSLA(
        min_throughput_bps=250_000.0,
        max_delay_steps=5.0,
        min_sinr_db=5.0,
        max_queue_bits=100_000.0,
    ),
    "MMTC": SliceSLA(
        min_throughput_bps=50_000.0,
        max_delay_steps=100.0,
        min_sinr_db=-5.0,
        max_queue_bits=250_000.0,
    ),
}


class WorkerReassociationEnv(gym.Env):
    """
    Worker-level environment for one manager-selected UE and one manager-selected mode.

    Usage:
        base_env = make_env(...).unwrapped  # or the MultiGNBWrapper directly
        worker_env = WorkerReassociationEnv(base_env)
        worker_env.set_task(ue_id=3, mode=WorkerMode.RELIABILITY_PROTECT)
        obs, info = worker_env.reset()
        obs, reward, terminated, truncated, info = worker_env.step(action)
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        base_env,
        horizon: int = 3,
        max_candidates: Optional[int] = None,
        thresholds: WorkerThresholds = WorkerThresholds(),
        reward_weights: WorkerRewardWeights = WorkerRewardWeights(),
        gamma_min_db: float = -5.0,
        max_load: float = 0.95,
        oscillation_n: int = 3,
        randomize_candidate_order: bool = True,
        slice_slas: Optional[Dict[str, SliceSLA]] = None,
    ):
        super().__init__()
        self.base_env = getattr(base_env, "unwrapped", base_env)
        self.horizon = int(horizon)
        self.max_candidates = int(max_candidates or self.base_env.max_candidates)
        self.thresholds = thresholds
        self.reward_weights = reward_weights
        self.gamma_min_db = float(gamma_min_db)
        self.max_load = float(max_load)
        self.near_full_load = 0.995
        self.oscillation_n = int(oscillation_n)
        self.randomize_candidate_order = bool(randomize_candidate_order)
        self.slice_slas = dict(DEFAULT_SLICE_SLAS)
        if slice_slas:
            self.slice_slas.update({str(k).upper(): v for k, v in slice_slas.items()})
        self._candidate_rng = np.random.default_rng()

        self.task_ue_id: Optional[int] = None
        self.task_mode: WorkerMode = WorkerMode.THROUGHPUT_REPAIR
        self.k = 0
        self.action_trace: List[int] = []
        self.selected_gnb_trace: List[Optional[int]] = []
        self.serving_gnb_trace: List[Optional[int]] = []
        self.candidate_trace: List[List[int]] = []
        self.feasibility_hints: Dict[Hashable, float] = {}
        self.start_metrics: Dict[str, float] = {}
        self.last_metrics: Dict[str, float] = {}
        self.last_info: Dict = {}
        self._episode_shaping_return = 0.0
        self._current_candidates: List = []

        self.mode_dim = len(WorkerMode)
        self.obs_dim = int(self.base_env.per_ue_obs_dim + self.mode_dim + 1)
        self.observation_space = gym.spaces.Box(
            low=-1e9,
            high=1e9,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Discrete(1 + self.max_candidates)

    # ------------------------- task API -------------------------
    def set_task(self, ue_id: int, mode: int | WorkerMode):
        if ue_id not in {ue.id for ue in self.base_env.get_all_ues()}:
            raise KeyError(f"Unknown UE id: {ue_id}")
        self.task_ue_id = int(ue_id)
        self.task_mode = WorkerMode(int(mode))
        self._current_candidates = []

    # ------------------------- Gym API -------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._candidate_rng = np.random.default_rng(seed)
        if self.task_ue_id is None:
            all_ues = self.base_env.get_all_ues()
            if not all_ues:
                raise RuntimeError("Worker env needs at least one UE in base_env")
            self.task_ue_id = all_ues[0].id

        self.k = 0
        self.action_trace = []
        self.selected_gnb_trace = []
        self.serving_gnb_trace = []
        self.candidate_trace = []
        self.start_metrics = self._snapshot_metrics(self.task_ue_id)
        self.last_metrics = dict(self.start_metrics)
        self.last_info = {}
        self._episode_shaping_return = 0.0
        self._refresh_candidate_order()
        return self._build_obs(), {"ue_id": self.task_ue_id, "mode": MODE_NAMES[self.task_mode]}

    def step(self, action):
        if self.task_ue_id is None:
            raise RuntimeError("Call set_task(...) or reset(...) before step(...)")

        action = int(np.asarray(action).reshape(-1)[0])
        action = int(np.clip(action, 0, self.max_candidates))

        before = self._snapshot_metrics(self.task_ue_id)
        candidate_ids = self._candidate_ids_for_task()
        handover_done, selected_gnb = self._apply_worker_action(action)
        self._advance_world_one_tick()
        after = self._snapshot_metrics(self.task_ue_id)

        self.k += 1
        self.action_trace.append(action)
        self.selected_gnb_trace.append(selected_gnb)
        self.serving_gnb_trace.append(None if after["serving_gnb"] < 0 else int(after["serving_gnb"]))
        self.candidate_trace.append(candidate_ids)
        self.last_metrics = after

        reward = self._low_level_reward(before, after, handover_done)
        self._episode_shaping_return += float(reward)
        success = self._mode_satisfied(self.start_metrics, after)
        terminated = bool(success)
        truncated = bool(self.k >= self.horizon)

        info = {
            "ue_id": self.task_ue_id,
            "mode": MODE_NAMES[self.task_mode],
            "action": action,
            "selected_gnb": selected_gnb,
            "candidate_gnbs": candidate_ids,
            "handover_done": bool(handover_done),
            "mode_satisfied": bool(success),
            "metrics_before": before,
            "metrics_after": after,
            "slice_type": self._slice_type_for_task(),
            "slice_qoe_before": self._slice_qoe_score(before),
            "slice_qoe_after": self._slice_qoe_score(after),
            "slice_violation_penalty": self._slice_violation_penalty(after),
        }

        if terminated or truncated:
            primary, modifier = self.diagnose_rollout()
            terminal_reward = self._terminal_reward(primary, modifier)
            reward += terminal_reward
            feasibility_key = self._feasibility_key(self.task_ue_id)
            f_old = self.feasibility_hints.get(feasibility_key, 0.5)
            f_new = update_feasibility_hint(f_old, primary, modifier)
            self.feasibility_hints[feasibility_key] = f_new

            info["primary_code"] = primary
            info["modifier_code"] = modifier
            info["reason_embedding"] = reason_embedding(primary, modifier)
            info["reason_embedding_names"] = list(REASON_EMBEDDING_NAMES)
            info["feasibility_hint_old"] = float(f_old)
            info["feasibility_hint"] = float(f_new)
            info["manager_worker_bonus"] = manager_worker_bonus(primary, modifier)
            info["terminal_reward"] = float(terminal_reward)
            info["episode_shaping_return"] = float(self._episode_shaping_return)
            info["diagnostics"] = self._diagnostic_summary(primary, modifier)

        self.last_info = info
        self._refresh_candidate_order()
        return self._build_obs(), float(reward), terminated, truncated, info

    # ------------------------- observation -------------------------
    def _build_obs(self) -> np.ndarray:
        ue = self.base_env.get_ue(self.task_ue_id)
        candidates = self._get_current_candidates()
        ue_obs = self.base_env.build_ue_observation(ue, candidates).astype(np.float32)

        mode_one_hot = np.zeros(self.mode_dim, dtype=np.float32)
        mode_one_hot[int(self.task_mode)] = 1.0

        tau_remaining = np.array([
            max(0.0, float(self.horizon - self.k) / max(float(self.horizon), 1.0))
        ], dtype=np.float32)

        obs = np.concatenate([ue_obs, mode_one_hot, tau_remaining]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-100.0)

    # ------------------------- action execution -------------------------
    def _candidate_ids_for_task(self) -> List[int]:
        return [int(g.id) for g in self._get_current_candidates()]

    def _apply_worker_action(self, action: int) -> Tuple[bool, Optional[int]]:
        ue = self.base_env.get_ue(self.task_ue_id)
        candidates = self._get_current_candidates()
        current_id = ue.serving_gnb
        target_gnb = self.base_env._interpret_action_for_ue(action, ue, candidates)
        target_id = None if target_gnb is None else int(target_gnb.id)

        handover_done = self.base_env._apply_handover_logic(ue, target_gnb)
        final_id = ue.serving_gnb

        if handover_done and current_id != final_id:
            old_gnb = self.base_env._get_gnb_by_id(current_id) if current_id is not None else None
            new_gnb = self.base_env._get_gnb_by_id(final_id) if final_id is not None else None
            if old_gnb is not None:
                old_gnb.detach_ue(ue.id)
            if new_gnb is not None:
                new_gnb.attach_ue(ue)

        ue.connected = final_id is not None
        return bool(handover_done), target_id

    def _get_current_candidates(self) -> List:
        if not self._current_candidates:
            self._refresh_candidate_order()
        return list(self._current_candidates)

    def _refresh_candidate_order(self):
        ue = self.base_env.get_ue(self.task_ue_id)
        candidates = self.base_env.get_candidate_gnbs(ue, top_k=self.max_candidates)
        serving_id = getattr(ue, "serving_gnb", None)

        serving = [
            gnb for gnb in candidates
            if serving_id is not None and gnb.id == serving_id
        ]
        alternatives = [
            gnb for gnb in candidates
            if serving_id is None or gnb.id != serving_id
        ][: self.max_candidates]

        if self.randomize_candidate_order and len(alternatives) > 1:
            order = self._candidate_rng.permutation(len(alternatives))
            alternatives = [alternatives[int(i)] for i in order]

        self._current_candidates = (serving[:1] + alternatives)[: self.max_candidates + 1]

    def _advance_world_one_tick(self):
        self.base_env._step_count += 1
        self.base_env._advance_gnbs()

        if hasattr(self.base_env, "_advance_mobility") and hasattr(self.base_env, "_run_radio_substeps"):
            self.base_env._advance_mobility()
            self.base_env._run_radio_substeps()
            self.base_env._refresh_control_batch()
            return

        if hasattr(self.base_env, "_advance_mobility_and_traffic"):
            self.base_env._advance_mobility_and_traffic()
        else:
            for tracked_ue in self.base_env.get_all_ues():
                mobility_dt = getattr(self.base_env, "mobility_dt", self.base_env.step_dt)
                tracked_ue.update_position(mobility_dt)
                self.base_env._apply_world_bounds(tracked_ue)
                tracked_ue.traffic_step()
                if tracked_ue.queue > 0:
                    tracked_ue.wait_time += 1
                else:
                    tracked_ue.wait_time = max(tracked_ue.wait_time - 1, 0)

        self.base_env._simulate_radio_and_service()
        self.base_env._refresh_control_batch()

    # ------------------------- metrics and rewards -------------------------
    def _snapshot_metrics(self, ue_id: int) -> Dict[str, float]:
        ue = self.base_env.get_ue(ue_id)
        serving = self.base_env._get_gnb_by_id(ue.serving_gnb) if ue.serving_gnb is not None else None
        sinr_db = self.base_env._get_sinr_db(serving, ue) if serving is not None else self.base_env.disconnect_sinr_db
        load = self.base_env._estimate_gnb_load(serving.id) if serving is not None else 1.0
        return {
            "serving_gnb": -1.0 if ue.serving_gnb is None else float(ue.serving_gnb),
            "connected": float(bool(ue.connected)),
            "queue": float(ue.queue),
            "throughput": float(ue.th),
            "bits": float(ue.bits),
            "delay": float(ue.wait_time),
            "sinr_db": float(sinr_db),
            "load": float(load),
        }

    def _low_level_reward(self, before: Dict[str, float], after: Dict[str, float], handover_done: bool) -> float:
        dT = (after["bits"] - before["bits"]) / 100_000.0
        dgamma = np.clip(after["sinr_db"] - before["sinr_db"], -10.0, 10.0)
        dD = np.clip(after["delay"] - before["delay"], -10.0, 10.0)
        outage = 1.0 - after["connected"]
        mode_bonus = 1.0 if self._mode_satisfied(before, after) else 0.0
        mode_progress = self._mode_progress(before, after)

        w = self.reward_weights
        return (
            w.throughput * dT
            + w.sinr * dgamma
            - w.delay * dD
            - w.handover * float(handover_done)
            - w.outage * outage
            + w.mode_progress * mode_progress
            + w.mode_bonus * mode_bonus
            + w.slice_utility * self._slice_utility_delta(before, after)
            - w.slice_violation * self._slice_violation_penalty(after)
        )

    def _slice_type_for_task(self) -> str:
        ue = self.base_env.get_ue(self.task_ue_id)
        return str(getattr(ue, "slice_type", "eMBB") or "eMBB").upper()

    def _slice_sla_for_task(self) -> SliceSLA:
        return self.slice_slas.get(self._slice_type_for_task(), self.slice_slas["EMBB"])

    def _slice_qoe_score(self, metrics: Dict[str, float]) -> float:
        sla = self._slice_sla_for_task()
        slice_type = self._slice_type_for_task()

        connected = float(metrics["connected"])
        th_score = np.clip(metrics["throughput"] / max(sla.min_throughput_bps, 1.0), 0.0, 1.0)
        delay_score = 1.0 - np.clip(metrics["delay"] / max(sla.max_delay_steps, 1.0), 0.0, 1.0)
        sinr_score = np.clip((metrics["sinr_db"] - self.base_env.disconnect_sinr_db) / max(sla.min_sinr_db - self.base_env.disconnect_sinr_db, 1.0), 0.0, 1.0)
        queue_score = 1.0 - np.clip(metrics["queue"] / max(sla.max_queue_bits, 1.0), 0.0, 1.0)

        if slice_type == "URLLC":
            score = 0.45 * delay_score + 0.35 * sinr_score + 0.15 * queue_score + 0.05 * th_score
        elif slice_type == "EMBB":
            score = 0.55 * th_score + 0.20 * queue_score + 0.15 * sinr_score + 0.10 * delay_score
        elif slice_type == "MMTC":
            score = 0.40 * queue_score + 0.30 * delay_score + 0.20 * sinr_score + 0.10 * th_score
        else:
            score = 0.35 * th_score + 0.25 * delay_score + 0.25 * sinr_score + 0.15 * queue_score

        return float(connected * score)

    def _slice_utility_delta(self, before: Dict[str, float], after: Dict[str, float]) -> float:
        return float(np.clip(self._slice_qoe_score(after) - self._slice_qoe_score(before), -1.0, 1.0))

    def _slice_violation_penalty(self, metrics: Dict[str, float]) -> float:
        sla = self._slice_sla_for_task()
        slice_type = self._slice_type_for_task()

        outage = 1.0 - float(metrics["connected"])
        delay_excess = max(0.0, metrics["delay"] - sla.max_delay_steps) / max(sla.max_delay_steps, 1.0)
        queue_excess = max(0.0, metrics["queue"] - sla.max_queue_bits) / max(sla.max_queue_bits, 1.0)
        sinr_deficit = max(0.0, sla.min_sinr_db - metrics["sinr_db"]) / 20.0
        th_deficit = max(0.0, sla.min_throughput_bps - metrics["throughput"]) / max(sla.min_throughput_bps, 1.0)

        if slice_type == "URLLC":
            penalty = 0.45 * delay_excess + 0.30 * sinr_deficit + 0.15 * outage + 0.10 * queue_excess
        elif slice_type == "EMBB":
            penalty = 0.45 * th_deficit + 0.25 * queue_excess + 0.20 * outage + 0.10 * sinr_deficit
        elif slice_type == "MMTC":
            penalty = 0.45 * queue_excess + 0.25 * outage + 0.20 * delay_excess + 0.10 * sinr_deficit
        else:
            penalty = 0.30 * th_deficit + 0.30 * delay_excess + 0.25 * sinr_deficit + 0.15 * outage

        return float(np.clip(penalty, 0.0, 3.0))

    def _mode_progress(self, before: Dict[str, float], after: Dict[str, float]) -> float:
        threshold = max(abs(float(self._mode_threshold())), 1e-6)
        progress = float(self._mode_gain(before, after)) / threshold
        return float(np.clip(progress, -1.0, 1.0))

    def _terminal_reward(self, primary: str, modifier: Optional[str]) -> float:
        w = self.reward_weights
        if primary == "SUCCESS":
            return float(w.success_bonus)
        if primary.startswith("ENV_"):
            neutralizer = -float(self._episode_shaping_return)
            if modifier == "PARTIAL_SUCCESS":
                neutralizer += float(w.partial_bonus)
            return neutralizer
        if primary == "POLICY_OSCILLATION":
            return -float(w.policy_oscillation_penalty)
        if primary == "POLICY_TIMEOUT":
            return -float(w.policy_timeout_penalty)
        if modifier == "PARTIAL_SUCCESS":
            return float(w.partial_bonus)
        return 0.0

    def _mode_gain(self, before: Dict[str, float], after: Dict[str, float]) -> float:
        if self.task_mode == WorkerMode.THROUGHPUT_REPAIR:
            return after["bits"] - before["bits"]
        if self.task_mode == WorkerMode.LOAD_OFFLOAD:
            return before["load"] - after["load"]
        if self.task_mode == WorkerMode.LATENCY_PROTECT:
            return before["delay"] - after["delay"]
        if self.task_mode == WorkerMode.RELIABILITY_PROTECT:
            return after["sinr_db"] - before["sinr_db"]
        if self.task_mode == WorkerMode.STABILITY_PRESERVE:
            stable = after["serving_gnb"] == before["serving_gnb"]
            if self.serving_gnb_trace:
                start_id = None if before["serving_gnb"] < 0 else int(before["serving_gnb"])
                stable = stable and all(g == start_id for g in self.serving_gnb_trace)
            return 1.0 if stable else -1.0
        raise ValueError(self.task_mode)

    def _mode_threshold(self) -> float:
        t = self.thresholds
        if self.task_mode == WorkerMode.THROUGHPUT_REPAIR:
            return t.throughput_bits
        if self.task_mode == WorkerMode.LOAD_OFFLOAD:
            return t.load_drop
        if self.task_mode == WorkerMode.LATENCY_PROTECT:
            return t.latency_drop_steps
        if self.task_mode == WorkerMode.RELIABILITY_PROTECT:
            return t.sinr_gain_db
        if self.task_mode == WorkerMode.STABILITY_PRESERVE:
            return 1.0
        raise ValueError(self.task_mode)

    def _mode_satisfied(self, before: Dict[str, float], after: Dict[str, float]) -> bool:
        if self.task_mode == WorkerMode.STABILITY_PRESERVE and self.k < self.horizon:
            return False

        mode_success = self._mode_gain(before, after) >= self._mode_threshold()
        sla = self._slice_sla_for_task()

        if self.task_mode == WorkerMode.THROUGHPUT_REPAIR:
            mode_success = mode_success or after["throughput"] >= sla.min_throughput_bps
        elif self.task_mode == WorkerMode.LATENCY_PROTECT:
            mode_success = mode_success or after["delay"] <= sla.max_delay_steps
        elif self.task_mode == WorkerMode.RELIABILITY_PROTECT:
            mode_success = mode_success or after["sinr_db"] >= sla.min_sinr_db

        return bool(mode_success and self._hard_slice_sla_satisfied(after))

    def _hard_slice_sla_satisfied(self, metrics: Dict[str, float]) -> bool:
        if metrics["connected"] <= 0.0:
            return False

        sla = self._slice_sla_for_task()
        slice_type = self._slice_type_for_task()

        if slice_type == "URLLC":
            return bool(
                metrics["delay"] <= sla.max_delay_steps
                and metrics["sinr_db"] >= sla.min_sinr_db
                and metrics["queue"] <= sla.max_queue_bits
            )
        if slice_type == "MMTC":
            return bool(metrics["queue"] <= sla.max_queue_bits)
        return True

    def _feasibility_key(self, ue_id: int) -> Hashable:
        return int(ue_id)

    # ------------------------- diagnostics -------------------------
    def diagnose_rollout(self) -> Tuple[str, Optional[str]]:
        ue = self.base_env.get_ue(self.task_ue_id)
        candidates = self.base_env.get_candidate_gnbs(ue, top_k=self.max_candidates)
        alt_candidates = [g for g in candidates if ue.serving_gnb is None or g.id != ue.serving_gnb]
        signal_ok = self._signal_ok_candidates(ue, alt_candidates)
        feasible = self._feasible_candidates(ue, alt_candidates)

        final = self.last_metrics or self._snapshot_metrics(self.task_ue_id)
        if self._mode_satisfied(self.start_metrics, final):
            return "SUCCESS", None

        if self.task_mode == WorkerMode.STABILITY_PRESERVE:
            primary = "POLICY_OSCILLATION" if self._is_oscillating() else "POLICY_TIMEOUT"
            return primary, None

        if not signal_ok:
            primary = "ENV_NO_CANDIDATE"
        elif self._all_signal_candidates_overloaded(ue, signal_ok):
            primary = "ENV_ALL_OVERLOADED"
        elif self._mode_unreachable(ue, feasible):
            primary = "ENV_MODE_UNREACHABLE"
        elif self._is_oscillating():
            primary = "POLICY_OSCILLATION"
        else:
            primary = "POLICY_TIMEOUT"

        achieved = self._mode_gain(self.start_metrics, final)
        partial_threshold = self.thresholds.partial_fraction * self._mode_threshold()
        modifier = "PARTIAL_SUCCESS" if achieved >= partial_threshold else None
        return primary, modifier

    def _diagnostic_summary(self, primary: str, modifier: Optional[str]) -> Dict:
        ue = self.base_env.get_ue(self.task_ue_id)
        candidates = self.base_env.get_candidate_gnbs(ue, top_k=self.max_candidates)
        alt_candidates = [g for g in candidates if ue.serving_gnb is None or g.id != ue.serving_gnb]
        feasible = self._feasible_candidates(ue, alt_candidates)
        best_gnb, best_gain = self._best_available_cell(ue, feasible)
        final = self.last_metrics or self._snapshot_metrics(self.task_ue_id)
        candidate_loads = {
            int(gnb.id): float(self.base_env._estimate_gnb_load(gnb.id))
            for gnb in candidates
        }
        sla = self._slice_sla_for_task()

        return {
            "primary_code": primary,
            "modifier_code": modifier,
            "mode": MODE_NAMES[self.task_mode],
            "slice_type": self._slice_type_for_task(),
            "slice_sla": {
                "min_throughput_bps": float(sla.min_throughput_bps),
                "max_delay_steps": float(sla.max_delay_steps),
                "min_sinr_db": float(sla.min_sinr_db),
                "max_queue_bits": float(sla.max_queue_bits),
            },
            "slice_qoe_start": float(self._slice_qoe_score(self.start_metrics)),
            "slice_qoe_final": float(self._slice_qoe_score(final)),
            "slice_violation_penalty": float(self._slice_violation_penalty(final)),
            "threshold": float(self._mode_threshold()),
            "achieved_gain": float(self._mode_gain(self.start_metrics, final)),
            "candidate_gnbs": [int(g.id) for g in candidates],
            "alt_candidate_gnbs": [int(g.id) for g in alt_candidates],
            "feasible_candidate_gnbs": [int(g.id) for g in feasible],
            "candidate_loads": candidate_loads,
            "max_load": float(self.max_load),
            "near_full_load": float(self.near_full_load),
            "best_available_gnb": None if best_gnb is None else int(best_gnb.id),
            "best_available_gain": float(best_gain),
            "action_trace": list(self.action_trace),
            "selected_gnb_trace": list(self.selected_gnb_trace),
            "serving_gnb_trace": list(self.serving_gnb_trace),
            "candidate_trace": [list(ids) for ids in self.candidate_trace],
        }

    def _feasible_candidates(self, ue, candidates: List) -> List:
        feasible = []
        for gnb in candidates:
            sinr_db = self.base_env._get_sinr_db(gnb, ue)
            load = self.base_env._estimate_gnb_load(gnb.id)
            if sinr_db >= self.gamma_min_db and self._load_feasible_for_mode(load):
                feasible.append(gnb)
        return feasible

    def _signal_ok_candidates(self, ue, candidates: List) -> List:
        return [
            gnb for gnb in candidates
            if self.base_env._get_sinr_db(gnb, ue) >= self.gamma_min_db
        ]

    def _load_feasible_for_mode(self, load: float) -> bool:
        load = float(load)
        if self.task_mode == WorkerMode.LOAD_OFFLOAD:
            return load < self.max_load
        return load < self.near_full_load

    def _all_signal_candidates_overloaded(self, ue, candidates: List) -> bool:
        if self.task_mode != WorkerMode.LOAD_OFFLOAD:
            return False
        return bool(candidates) and all(
            self.base_env._estimate_gnb_load(gnb.id) >= self.max_load
            for gnb in candidates
        )

    def _best_available_cell(self, ue, candidates: List):
        if not candidates:
            return None, -np.inf

        scored = [(self._estimated_gain_for_candidate(ue, c), c) for c in candidates]
        best_gain, best_gnb = max(scored, key=lambda item: item[0])
        return best_gnb, float(best_gain)

    def _mode_unreachable(self, ue, candidates: List) -> bool:
        if self.task_mode == WorkerMode.STABILITY_PRESERVE:
            return False
        if not candidates:
            return True
        _, best_gain = self._best_available_cell(ue, candidates)
        return best_gain < self._mode_threshold()

    def _estimated_gain_for_candidate(self, ue, gnb) -> float:
        serving = self.base_env._get_gnb_by_id(ue.serving_gnb) if ue.serving_gnb is not None else None
        current = self._snapshot_metrics(ue.id)
        sinr_c = self.base_env._get_sinr_db(gnb, ue)
        load_c = self.base_env._estimate_gnb_load(gnb.id)

        if self.task_mode == WorkerMode.THROUGHPUT_REPAIR:
            prbs = max(int(getattr(gnb, "n_prbs", 1)), 1)
            return float(self.base_env._estimate_bits_for_ue(ue, sinr_c, prbs, gnb) - current["bits"])
        if self.task_mode == WorkerMode.LOAD_OFFLOAD:
            return float(current["load"] - load_c)
        if self.task_mode == WorkerMode.LATENCY_PROTECT:
            # Proxy: better load and SINR should lower waiting time.
            sinr_now = current["sinr_db"]
            return float(max(0.0, (sinr_c - sinr_now) / 5.0) + max(0.0, current["load"] - load_c) * 5.0)
        if self.task_mode == WorkerMode.RELIABILITY_PROTECT:
            return float(sinr_c - current["sinr_db"])
        if self.task_mode == WorkerMode.STABILITY_PRESERVE:
            return 1.0 if serving is not None and gnb.id == serving.id else -1.0
        raise ValueError(self.task_mode)

    def _is_oscillating(self) -> bool:
        trace = [x for x in self.serving_gnb_trace if x is not None]
        if len(trace) < self.oscillation_n + 1:
            return False
        switches = 0
        for a, b in zip(trace[:-1], trace[1:]):
            if a != b:
                switches += 1
                if switches >= self.oscillation_n:
                    return True
            else:
                switches = 0
        return False


def reason_embedding(primary: str, modifier: Optional[str]) -> np.ndarray:
    vec = np.zeros(len(PRIMARY_CODES) + 1, dtype=np.float32)
    if primary in PRIMARY_CODES:
        vec[PRIMARY_CODES.index(primary)] = 1.0
    if modifier == "PARTIAL_SUCCESS":
        vec[-1] = 1.0
    return vec


def manager_worker_bonus(
    primary: str,
    modifier: Optional[str],
    beta_success: float = 1.0,
    epsilon_partial: float = 0.25,
) -> float:
    """
    Positive-only worker outcome term for the manager reward.

    POLICY_* and ENV_* outcomes return 0 rather than a negative penalty. Their
    effects should reach the manager through the global utility delta and the
    reason/feasibility context, not through direct blame for worker execution.
    """
    if primary == "SUCCESS":
        return float(beta_success)
    if modifier == "PARTIAL_SUCCESS":
        return float(epsilon_partial)
    return 0.0


def update_feasibility_hint(
    f_old: float,
    primary: str,
    modifier: Optional[str],
    alpha: float = 0.10,
    alpha_env: float = 0.02,
    xi_partial: float = 0.50,
) -> float:
    f = float(np.clip(f_old, 0.1, 0.9))
    if primary == "SUCCESS":
        f = f + alpha * (1.0 - f)
    elif modifier == "PARTIAL_SUCCESS":
        f = f + alpha * (xi_partial - f)
    elif primary.startswith("ENV_"):
        f = f - alpha_env * f
    elif primary.startswith("POLICY_"):
        f = f - alpha * f
    return float(np.clip(f, 0.1, 0.9))
