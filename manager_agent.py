#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
High-level HRL manager for slice-aware multi-UE reassociation.

The manager observes a fixed-size table of UE features, emits continuous
scores/mode logits, selects a group with the HRL v3 stable sampling rule, and
delegates sequential reassociation to WorkerReassociationEnv.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from worker_agent import (
    MANAGER_WORKER_MODES,
    MODE_NAMES,
    WorkerMode,
    WorkerReassociationEnv,
)


@dataclass
class ManagerConfig:
    max_manager_ues: int = 64
    max_group_size: int = 5
    score_decay: float = 0.95
    selection_tau: float = 0.5
    handover_penalty: float = 0.01
    worker_horizon: int = 3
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
    return str(getattr(ue, "slice_type", "eMBB") or "eMBB").upper()


def compute_global_utility(base_env, handover_count: int = 0, handover_penalty: float = 0.01) -> float:
    """
    PDF utility:
        eMBB: mean log(T + 0.01)
        URLLC: negative mean delay/outage cost
        mMTC: mean connected indicator
        minus handover penalty
    """
    buckets = {"EMBB": [], "URLLC": [], "MMTC": []}

    for ue in base_env.get_all_ues():
        st = _slice_type(ue)
        if st not in buckets:
            st = "EMBB"
        buckets[st].append(ue)

    def mean_or_zero(values):
        return float(np.mean(values)) if values else 0.0

    embb = mean_or_zero([
        np.log(max(float(getattr(ue, "th", 0.0)) / 1_000_000.0, 0.0) + 0.01)
        for ue in buckets["EMBB"]
    ])
    urllc = -mean_or_zero([
        float(getattr(ue, "wait_time", 0.0))
        + 0.1 * float(not bool(getattr(ue, "connected", True)))
        for ue in buckets["URLLC"]
    ])
    mmtc = mean_or_zero([
        float(bool(getattr(ue, "connected", True)))
        for ue in buckets["MMTC"]
    ])

    return float(embb + urllc + mmtc - float(handover_penalty) * int(handover_count))


class HRLManagerEnv(gym.Env):
    """
    Manager-level Gymnasium environment.

    Action layout:
        [UE score logits for max_manager_ues,
         group-size logits for K=1..Kmax,
         mode logits for MANAGER_WORKER_MODES]

    Observation layout:
        max_manager_ues rows, each row:
        [Q, T_Mbps, D, SINR, serving_load, recent_ho, outage, feasibility,
         is_eMBB, is_URLLC, is_mMTC, valid_mask]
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
        self.worker_env = WorkerReassociationEnv(
            self.base_env,
            horizon=self.config.worker_horizon,
            randomize_candidate_order=True,
        )

        self.per_ue_dim = 12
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
        mode = MANAGER_WORKER_MODES[int(np.argmax(mode_logits[: self.mode_dim]))]

        utility_before = compute_global_utility(
            self.base_env,
            handover_count=0,
            handover_penalty=self.config.handover_penalty,
        )
        handovers_before = len(getattr(self.base_env, "handover_events", []))

        worker_infos = []
        for ue in selected_ues:
            info = self._run_worker_for_ue(int(ue.id), mode)
            worker_infos.append(info)
            if "feasibility_hint" in info:
                self.feasibility_hints[int(ue.id)] = float(info["feasibility_hint"])

        handovers_after = len(getattr(self.base_env, "handover_events", []))
        handover_delta = max(0, handovers_after - handovers_before)
        utility_after = compute_global_utility(
            self.base_env,
            handover_count=handover_delta,
            handover_penalty=self.config.handover_penalty,
        )
        reward = float(utility_after - utility_before)
        self.last_utility = utility_after

        obs = self._build_manager_observation()
        terminated = False
        truncated = bool(getattr(self.base_env, "_step_count", 0) >= getattr(self.base_env, "max_episode_steps", 100))
        info = {
            "global_utility_before": float(utility_before),
            "global_utility": float(utility_after),
            "manager_reward": reward,
            "selected_ue_ids": [int(ue.id) for ue in selected_ues],
            "selected_mode": MODE_NAMES[mode],
            "group_size": int(k),
            "handover_delta": int(handover_delta),
            "worker_infos": worker_infos,
        }
        self.last_info = info
        return obs, reward, terminated, truncated, info

    def _rank_visible_ues(self) -> List:
        ues = list(self.base_env.get_all_ues())
        ues.sort(key=self._manager_priority_score, reverse=True)
        return ues[: self.config.max_manager_ues]

    def _manager_priority_score(self, ue) -> float:
        serving_load = self._serving_load(ue)
        sinr = self._safe_sinr(ue)
        return float(
            2.0 * float(not bool(getattr(ue, "connected", True)))
            + 1.5 * max(0.0, (10.0 - sinr) / 30.0)
            + min(float(getattr(ue, "queue", 0.0)) / 100_000.0, 1.0)
            + min(float(getattr(ue, "wait_time", 0.0)) / 100.0, 1.0)
            + serving_load
        )

    def _select_group_indices(self, smoothed_scores: np.ndarray, k: int) -> List[int]:
        n = len(smoothed_scores)
        if n <= k:
            return list(range(n))
        if not self.config.stochastic_selection:
            return list(np.argsort(smoothed_scores)[-k:][::-1])

        # Exact softmax over combinations for small visible sets; weighted
        # sampling fallback keeps large SUMO populations cheap.
        if n <= 18:
            groups = list(combinations(range(n), k))
            group_scores = np.asarray([sum(smoothed_scores[i] for i in g) for g in groups])
            probs = _softmax(group_scores, tau=self.config.selection_tau)
            return list(groups[int(self.rng.choice(len(groups), p=probs))])

        probs = _softmax(smoothed_scores, tau=self.config.selection_tau)
        return list(self.rng.choice(n, size=k, replace=False, p=probs))

    def _run_worker_for_ue(self, ue_id: int, mode: WorkerMode) -> Dict:
        self.worker_env.set_task(ue_id=ue_id, mode=mode)
        obs, info = self.worker_env.reset()
        del info

        final_info = {}
        for _ in range(self.config.worker_horizon):
            if self.worker_model is not None:
                action, _ = self.worker_model.predict(obs, deterministic=True)
            else:
                action = self._heuristic_worker_action()
            obs, _reward, terminated, truncated, final_info = self.worker_env.step(action)
            if terminated or truncated:
                break
        return dict(final_info)

    def _heuristic_worker_action(self) -> int:
        ue = self.base_env.get_ue(self.worker_env.task_ue_id)
        candidates = self.worker_env._get_current_candidates()
        serving_id = getattr(ue, "serving_gnb", None)
        alternatives = [g for g in candidates if serving_id is None or g.id != serving_id]

        best_action = 0
        best_gain = 0.0
        for idx, gnb in enumerate(alternatives[: self.worker_env.max_candidates], start=1):
            gain = float(self.worker_env._estimated_gain_for_candidate(ue, gnb))
            if gain > best_gain:
                best_gain = gain
                best_action = idx
        return int(best_action)

    def _build_manager_observation(self) -> np.ndarray:
        rows = []
        for ue in self._rank_visible_ues():
            rows.append(self._ue_manager_features(ue))

        while len(rows) < self.config.max_manager_ues:
            rows.append(np.zeros(self.per_ue_dim, dtype=np.float32))

        obs = np.concatenate(rows[: self.config.max_manager_ues]).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-100.0)

    def _ue_manager_features(self, ue) -> np.ndarray:
        st = _slice_type(ue)
        serving_load = self._serving_load(ue)
        sinr = self._safe_sinr(ue)
        recent_ho = self._recent_handover_count(ue)
        f = self.feasibility_hints.get(int(ue.id), 0.5)
        return np.asarray([
            min(float(getattr(ue, "queue", 0.0)) / 1_000_000.0, 10.0),
            float(getattr(ue, "th", 0.0)) / 1_000_000.0,
            float(getattr(ue, "wait_time", 0.0)),
            sinr,
            serving_load,
            float(recent_ho),
            float(not bool(getattr(ue, "connected", True))),
            float(np.clip(f, 0.1, 0.9)),
            1.0 if st == "EMBB" else 0.0,
            1.0 if st == "URLLC" else 0.0,
            1.0 if st == "MMTC" else 0.0,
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
