#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
High-level HRL manager for slice-aware multi-UE reassociation.

The manager observes a fixed-size table of UE features, emits UE scores,
group-size logits, and worker-mode logits, then delegates one selected UE group
to WorkerEnv.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from worker_env import LOAD_MAX, MODE_NAMES, SLICE_SLA, WorkerEnv, WorkerMode


MANAGER_WORKER_MODES = [
    WorkerMode.THROUGHPUT_REPAIR,
    WorkerMode.LATENCY_PROTECT,
    WorkerMode.CONNECTIVITY_RESTORE,
    WorkerMode.LOAD_OFFLOAD,
]

MANAGER_PER_UE_DIM = 16


@dataclass
class ManagerConfig:
    max_manager_ues: int = 64
    max_group_size: int = 5
    score_decay: float = 0.95
    selection_tau: float = 0.5
    handover_penalty: float = 0.01
    worker_horizon: int = 1
    stochastic_selection: bool = True


def _softmax(x: np.ndarray, tau: float = 1.0) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    tau = max(float(tau), 1e-6)
    z = x / tau
    z = z - np.max(z)
    p = np.exp(z)
    total = float(np.sum(p))
    if total <= 0.0 or not np.isfinite(total):
        return np.ones_like(p) / max(len(p), 1)
    return p / total


def _slice_type(ue) -> str:
    st = str(getattr(ue, "slice_type", "eMBB") or "eMBB").upper()
    if st == "URLLC":
        return "URLLC"
    if st in {"MMTC", "MTC"}:
        return "MMTC"
    return "EMBB"


def compute_global_utility(
    base_env,
    handover_count: int = 0,
    handover_penalty: float = 0.01,
    return_components: bool = False,
):
    """
    Slice-aware manager utility. The manager reward is the delta of this value.

    Components:
      eMBB  -> logarithmic throughput satisfaction, minus outage cost
      URLLC -> low latency/load pressure, minus outage cost
      mMTC  -> connectivity satisfaction
      global -> load-balance and handover penalties
    """
    buckets = {"EMBB": [], "URLLC": [], "MMTC": []}
    for ue in base_env.get_all_ues():
        buckets[_slice_type(ue)].append(ue)

    def mean_or_zero(values):
        return float(np.mean(values)) if values else 0.0

    step_dt = float(getattr(base_env, "step_dt", 1e-3))

    def serving_load(ue) -> float:
        serving = getattr(ue, "serving_gnb", None)
        if serving is None:
            return 1.0
        return float(base_env._estimate_gnb_load(serving))

    def tput_ratio(ue, st: str) -> float:
        target = max(float(SLICE_SLA[st]["min_tput_bps"]), 1.0)
        return float(np.clip(float(getattr(ue, "th", 0.0)) / target, 0.0, 2.0))

    def delay_ratio(ue, st: str) -> float:
        target = max(float(SLICE_SLA[st]["max_delay_s"]), 1e-9)
        return float(np.clip(float(getattr(ue, "wait_time", 0.0)) * step_dt / target, 0.0, 2.0))

    embb = mean_or_zero([
        np.log1p(tput_ratio(ue, "EMBB")) / np.log(3.0)
        - 0.5 * float(not bool(getattr(ue, "connected", True)))
        for ue in buckets["EMBB"]
    ])

    urllc = mean_or_zero([
        1.0
        - max(
            delay_ratio(ue, "URLLC"),
            max(0.0, serving_load(ue) - LOAD_MAX) / max(1.0 - LOAD_MAX, 1e-6),
        )
        - float(not bool(getattr(ue, "connected", True)))
        for ue in buckets["URLLC"]
    ])

    mmtc = mean_or_zero([
        float(bool(getattr(ue, "connected", True)))
        for ue in buckets["MMTC"]
    ])

    loads = [
        float(base_env._estimate_gnb_load(gnb.id))
        for gnb in getattr(base_env, "gnbs", [])
    ]
    load_std = float(np.std(loads)) if loads else 0.0
    handover_cost = float(handover_penalty) * int(handover_count)
    utility = float(embb + urllc + mmtc - 0.5 * load_std - handover_cost)

    if not return_components:
        return utility

    return utility, {
        "embb_utility": float(embb),
        "urllc_utility": float(urllc),
        "mmtc_utility": float(mmtc),
        "load_std": float(load_std),
        "handover_cost": float(handover_cost),
        "utility": float(utility),
    }


class HRLManagerEnv(gym.Env):
    """
    Manager-level Gymnasium environment.

    Action layout:
        [UE score logits for max_manager_ues,
         group-size logits for K=1..Kmax,
         mode logits for MANAGER_WORKER_MODES]

    Observation layout, repeated per visible UE:
        [queue_n, tput_n, delay_n, sinr_n, serving_load, best_gain_n,
         best_target_load, best_target_capacity, outage, recent_ho_n,
         feasibility, slice_eMBB, slice_URLLC, slice_mMTC,
         score_ema_n, valid_mask]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        base_env,
        worker_model=None,
        config: ManagerConfig = ManagerConfig(),
        seed: int = 42,
    ):
        super().__init__()
        self.base_env = getattr(base_env, "unwrapped", base_env)
        self.worker_model = worker_model
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.worker_env = WorkerEnv(
            self.base_env,
            group_size=self.config.max_group_size,
        )

        self.per_ue_dim = MANAGER_PER_UE_DIM
        self.mode_dim = len(MANAGER_WORKER_MODES)
        self.action_dim = (
            self.config.max_manager_ues
            + self.config.max_group_size
            + self.mode_dim
        )
        self.observation_space = gym.spaces.Box(
            low=-1e9,
            high=1e9,
            shape=(self.config.max_manager_ues * self.per_ue_dim,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(self.action_dim,),
            dtype=np.float32,
        )

        self.score_ema: Dict[int, float] = {}
        self.feasibility_hints: Dict[int, float] = {}
        self.last_utility = 0.0
        self.last_info: Dict = {}

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        obs, info = self.base_env.reset(seed=seed, options=options)
        del obs
        self.score_ema.clear()
        self.last_utility = compute_global_utility(
            self.base_env,
            handover_count=0,
            handover_penalty=self.config.handover_penalty,
        )
        manager_obs = self._build_manager_observation()
        self.last_info = {"base_info": info, "global_utility": self.last_utility}
        return manager_obs, dict(self.last_info)

    def step(self, action):
        ranked_ues = self._rank_visible_ues()
        if not ranked_ues:
            obs = self._build_manager_observation()
            info = {"global_utility": self.last_utility, "selected_ue_ids": []}
            return obs, 0.0, False, True, info

        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size < self.action_dim:
            action = np.pad(action, (0, self.action_dim - action.size))
        action = np.nan_to_num(action[: self.action_dim], nan=0.0, posinf=10.0, neginf=-10.0)

        ue_logits = action[: self.config.max_manager_ues]
        k_logits_start = self.config.max_manager_ues
        k_logits = action[k_logits_start:k_logits_start + self.config.max_group_size]
        mode_logits = action[k_logits_start + self.config.max_group_size:]

        k = int(np.argmax(k_logits)) + 1
        k = min(k, len(ranked_ues), self.config.max_group_size)

        visible_scores = ue_logits[: len(ranked_ues)]
        for ue, raw_score in zip(ranked_ues, visible_scores):
            prev = self.score_ema.get(ue.id, float(raw_score))
            self.score_ema[ue.id] = (
                self.config.score_decay * prev
                + (1.0 - self.config.score_decay) * float(raw_score)
            )
        smoothed = np.asarray([self.score_ema.get(ue.id, 0.0) for ue in ranked_ues], dtype=float)

        selected_indices = self._select_group_indices(smoothed, k)
        selected_ues = [ranked_ues[i] for i in selected_indices]
        selected_ids = [int(ue.id) for ue in selected_ues]
        mode = MANAGER_WORKER_MODES[int(np.argmax(mode_logits[: self.mode_dim]))]

        utility_before, before_components = compute_global_utility(
            self.base_env,
            handover_count=0,
            handover_penalty=self.config.handover_penalty,
            return_components=True,
        )
        handovers_before = len(getattr(self.base_env, "handover_events", []))

        worker_info = self._run_worker_for_group(selected_ids, mode)
        for uid, hint in worker_info.get("feasibility_hints", {}).items():
            self.feasibility_hints[int(uid)] = float(hint)

        handovers_after = len(getattr(self.base_env, "handover_events", []))
        handover_delta = max(0, handovers_after - handovers_before)
        utility_after, after_components = compute_global_utility(
            self.base_env,
            handover_count=handover_delta,
            handover_penalty=self.config.handover_penalty,
            return_components=True,
        )
        reward = float(np.clip(utility_after - utility_before, -5.0, 5.0))
        self.last_utility = utility_after

        obs = self._build_manager_observation()
        terminated = False
        truncated = bool(
            getattr(self.base_env, "_step_count", 0)
            >= getattr(self.base_env, "max_episode_steps", 100)
        )
        info = {
            "global_utility_before": float(utility_before),
            "global_utility": float(utility_after),
            "manager_reward": reward,
            "selected_ue_ids": selected_ids,
            "selected_mode": MODE_NAMES[mode],
            "group_size": int(k),
            "handover_delta": int(handover_delta),
            "worker_info": worker_info,
            "utility_components_before": before_components,
            "utility_components_after": after_components,
        }
        self.last_info = info
        return obs, reward, terminated, truncated, info

    def _rank_visible_ues(self) -> List:
        ues = list(self.base_env.get_all_ues())
        ues.sort(key=self._manager_priority_score, reverse=True)
        return ues[: self.config.max_manager_ues]

    def _manager_priority_score(self, ue) -> float:
        st = _slice_type(ue)
        sla = SLICE_SLA[st]
        serving_load = self._serving_load(ue)
        sinr = self._safe_sinr(ue)
        step_dt = float(getattr(self.base_env, "step_dt", 1e-3))
        delay_n = float(getattr(ue, "wait_time", 0.0)) * step_dt / max(float(sla["max_delay_s"]), 1e-9)
        tput_deficit = max(0.0, 1.0 - float(getattr(ue, "th", 0.0)) / max(float(sla["min_tput_bps"]), 1.0))
        best = self._best_candidate_features(ue)
        return float(
            3.0 * float(not bool(getattr(ue, "connected", True)))
            + 1.5 * tput_deficit
            + 1.5 * max(0.0, delay_n)
            + 1.5 * max(0.0, (10.0 - sinr) / 30.0)
            + serving_load
            + best["feasibility"]
        )

    def _select_group_indices(self, smoothed_scores: np.ndarray, k: int) -> List[int]:
        n = len(smoothed_scores)
        if n <= k:
            return list(range(n))
        if not self.config.stochastic_selection:
            return list(np.argsort(smoothed_scores)[-k:][::-1])

        if n <= 18:
            groups = list(combinations(range(n), k))
            group_scores = np.asarray([sum(smoothed_scores[i] for i in g) for g in groups])
            probs = _softmax(group_scores, tau=self.config.selection_tau)
            return list(groups[int(self.rng.choice(len(groups), p=probs))])

        probs = _softmax(smoothed_scores, tau=self.config.selection_tau)
        return list(self.rng.choice(n, size=k, replace=False, p=probs))

    def _run_worker_for_group(self, ue_ids: List[int], mode: WorkerMode) -> Dict:
        self.worker_env.set_task(ue_ids=ue_ids, mode=mode)
        obs, _info = self.worker_env.reset()

        final_info: Dict = {}
        for _ in range(max(1, int(self.config.worker_horizon))):
            if self.worker_model is not None:
                action, _ = self.worker_model.predict(obs, deterministic=True)
            else:
                action = self._heuristic_worker_action()
            obs, _reward, terminated, truncated, final_info = self.worker_env.step(action)
            if terminated or truncated:
                break

        known_ids = {ue.id for ue in self.base_env.get_all_ues()}
        final_info = dict(final_info)
        final_info["feasibility_hints"] = {
            int(uid): self._best_candidate_feasibility(self.base_env.get_ue(int(uid)))
            for uid in ue_ids
            if int(uid) in known_ids
        }
        return final_info

    def _heuristic_worker_action(self) -> np.ndarray:
        actions = np.zeros(self.config.max_group_size, dtype=int)
        for idx, uid in enumerate(self.worker_env.task_ue_ids[: self.config.max_group_size]):
            try:
                ue = self.base_env.get_ue(uid)
            except (KeyError, AttributeError):
                continue

            candidates = self.worker_env._candidates.get(uid, [])
            serving_id = getattr(ue, "serving_gnb", None)
            alternatives = [g for g in candidates if serving_id is None or g.id != serving_id]

            best_action = 0
            best_score = 0.0
            for action_idx, gnb in enumerate(alternatives[: self.worker_env.max_cands], start=1):
                score = self._candidate_score_for_mode(ue, gnb, self.worker_env.task_mode)
                if score > best_score:
                    best_score = score
                    best_action = action_idx
            actions[idx] = int(best_action)
        return actions

    def _build_manager_observation(self) -> np.ndarray:
        rows = [self._ue_manager_features(ue) for ue in self._rank_visible_ues()]
        while len(rows) < self.config.max_manager_ues:
            rows.append(np.zeros(self.per_ue_dim, dtype=np.float32))

        obs = np.concatenate(rows[: self.config.max_manager_ues]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6)

    def _ue_manager_features(self, ue) -> np.ndarray:
        st = _slice_type(ue)
        sla = SLICE_SLA[st]
        serving_load = self._serving_load(ue)
        sinr = self._safe_sinr(ue)
        recent_ho = self._recent_handover_count(ue)
        best = self._best_candidate_features(ue)
        feasibility = self.feasibility_hints.get(int(ue.id), best["feasibility"])
        score_ema = float(self.score_ema.get(int(ue.id), 0.0))
        step_dt = float(getattr(self.base_env, "step_dt", 1e-3))

        queue_n = float(np.clip(float(getattr(ue, "queue", 0.0)) / 1_000_000.0, 0.0, 10.0))
        tput_n = float(np.clip(float(getattr(ue, "th", 0.0)) / max(float(sla["min_tput_bps"]), 1.0), 0.0, 5.0))
        delay_n = float(np.clip(float(getattr(ue, "wait_time", 0.0)) * step_dt / max(float(sla["max_delay_s"]), 1e-9), 0.0, 5.0))
        sinr_n = float(np.clip(sinr / 30.0, -1.0, 1.0))

        return np.asarray([
            queue_n,
            tput_n,
            delay_n,
            sinr_n,
            serving_load,
            best["gain"],
            best["load"],
            best["capacity"],
            float(not bool(getattr(ue, "connected", True))),
            float(np.clip(recent_ho / 10.0, 0.0, 1.0)),
            float(np.clip(feasibility, 0.0, 1.0)),
            1.0 if st == "EMBB" else 0.0,
            1.0 if st == "URLLC" else 0.0,
            1.0 if st == "MMTC" else 0.0,
            float(np.clip(score_ema / 10.0, -1.0, 1.0)),
            1.0,
        ], dtype=np.float32)

    def _serving_load(self, ue) -> float:
        serving_id = getattr(ue, "serving_gnb", None)
        if serving_id is None:
            return 1.0
        return float(self.base_env._estimate_gnb_load(serving_id))

    def _safe_sinr(self, ue) -> float:
        serving = self.base_env._get_gnb_by_id(getattr(ue, "serving_gnb", None))
        if serving is None:
            return float(getattr(self.base_env, "disconnect_sinr_db", -100.0))
        sinr = float(self.base_env._get_sinr_db(serving, ue))
        return sinr if np.isfinite(sinr) else float(getattr(self.base_env, "disconnect_sinr_db", -100.0))

    def _best_candidate_features(self, ue) -> Dict[str, float]:
        serving = self.base_env._get_gnb_by_id(getattr(ue, "serving_gnb", None))
        serving_sinr = self._safe_sinr(ue)
        best_gain = 0.0
        best_load = 1.0
        best_capacity = 0.0
        best_score = -np.inf

        for gnb in self.base_env.get_candidate_gnbs(ue, top_k=3):
            if serving is not None and gnb.id == serving.id:
                continue
            sinr = float(self.base_env._get_sinr_db(gnb, ue))
            if not np.isfinite(sinr):
                continue
            gain = float(np.clip((sinr - serving_sinr) / 30.0, -1.0, 1.0))
            load = float(self.base_env._estimate_gnb_load(gnb.id))
            capacity = self._est_capacity(gnb, sinr)
            score = gain + 0.5 * capacity - 0.5 * load
            if score > best_score:
                best_gain = gain
                best_load = load
                best_capacity = capacity
                best_score = score

        feasibility = float(np.clip(0.5 + 0.5 * best_gain + 0.25 * best_capacity - 0.25 * best_load, 0.0, 1.0))
        return {
            "gain": float(best_gain),
            "load": float(best_load),
            "capacity": float(best_capacity),
            "feasibility": feasibility,
        }

    def _best_candidate_feasibility(self, ue) -> float:
        return float(self._best_candidate_features(ue)["feasibility"])

    def _candidate_score_for_mode(self, ue, gnb, mode: WorkerMode) -> float:
        current_sinr = self._safe_sinr(ue)
        target_sinr = float(self.base_env._get_sinr_db(gnb, ue))
        if not np.isfinite(target_sinr):
            return 0.0

        gain = (target_sinr - current_sinr) / 30.0
        target_load = float(self.base_env._estimate_gnb_load(gnb.id))
        current_load = self._serving_load(ue)
        load_gain = current_load - target_load
        capacity = self._est_capacity(gnb, target_sinr)

        if mode == WorkerMode.LOAD_OFFLOAD:
            return float(load_gain)
        if mode == WorkerMode.LATENCY_PROTECT:
            return float(0.7 * load_gain + 0.3 * max(gain, 0.0))
        if mode == WorkerMode.CONNECTIVITY_RESTORE:
            return float(max(gain, 0.0) + capacity)
        return float(0.7 * max(gain, 0.0) + 0.3 * capacity)

    def _est_capacity(self, gnb, sinr_db: float) -> float:
        if gnb is None or not np.isfinite(sinr_db):
            return 0.0
        prbs = max(int(getattr(gnb, "n_prbs", 1)), 1)
        sinr_l = max(10.0 ** (sinr_db / 10.0), 1e-6)
        se = float(np.clip(np.log2(1.0 + sinr_l), 0.0, 8.0))
        cap_bps = prbs * 180e3 * se
        return float(np.clip(cap_bps / 100e6, 0.0, 1.0))

    def _recent_handover_count(self, ue) -> int:
        events = getattr(self.base_env, "handover_events", [])
        step = int(getattr(self.base_env, "_step_count", 0))
        return sum(
            1 for event in events
            if int(event.get("ue_id", -1)) == int(ue.id)
            and step - int(event.get("step", -10_000)) <= 20
        )


class LyapunovLearningRateCallback(BaseCallback):
    def __init__(self, delta: float = 0.05, patience: int = 10, factor: float = 0.9, verbose: int = 1):
        super().__init__(verbose=verbose)
        self.delta = float(delta)
        self.patience = int(patience)
        self.factor = float(factor)
        self.counter = 0
        self.lr = None

    def _on_training_start(self) -> None:
        self.lr = float(self.model.lr_schedule(1.0))

    def _on_step(self) -> bool:
        infos: Sequence[Dict] = self.locals.get("infos", [])
        for info in infos:
            reward = float(info.get("manager_reward", 0.0))
            if reward < -self.delta:
                self.counter += 1
            else:
                self.counter = max(0, self.counter - 1)

            if self.counter > self.patience:
                self.lr = float(self.lr) * self.factor
                self.model.learning_rate = self.lr
                self.model.lr_schedule = lambda _: self.lr
                self.counter = 0
                if self.verbose:
                    print(f"[lyapunov] reducing manager learning rate to {self.lr:.3e}")
        return True
