#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified HRL worker environment for joint UE reassociation.

Architecture (from simplified_hrl_slice_ue_reassociation.pdf):
  - Group size K=5 UEs, selected externally by HeuristicManager.
  - Action: MultiDiscrete([4]*5)  →  0=stay, 1/2/3=move to candidate cell
  - Observation: 5 × 22 = 110 features
  - Reward: mean slice-improvement − handover penalty − overload penalty
"""
from __future__ import annotations

from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np


# ---------------------------------------------------------------------------
# Mode definitions (§3.2 of the PDF)
# ---------------------------------------------------------------------------

class WorkerMode(IntEnum):
    THROUGHPUT_REPAIR    = 0
    LATENCY_PROTECT      = 1
    CONNECTIVITY_RESTORE = 2
    LOAD_OFFLOAD         = 3


MODE_NAMES: Dict[WorkerMode, str] = {
    WorkerMode.THROUGHPUT_REPAIR:    "throughput-repair",
    WorkerMode.LATENCY_PROTECT:      "latency-protect",
    WorkerMode.CONNECTIVITY_RESTORE: "connectivity-restore",
    WorkerMode.LOAD_OFFLOAD:         "load-offload",
}

# ---------------------------------------------------------------------------
# SLA targets per slice (used for normalisation and reward)
# ---------------------------------------------------------------------------

SLICE_SLA: Dict[str, Dict] = {
    "EMBB":  {"min_tput_bps": 1_000_000.0, "max_delay_s": 0.050},
    "URLLC": {"min_tput_bps":   250_000.0, "max_delay_s": 0.005},
    "MMTC":  {"min_tput_bps":    50_000.0, "max_delay_s": 0.100},
}

GROUP_SIZE    = 5
MAX_CANDS     = 3   # alternatives (excluding serving)
LOAD_MAX      = 0.8

# per-UE feature layout (eq. 19-22 of the PDF):
#   slice_oh(3) + [T, D, SINR, load, outage, h](6) + mode_oh(4) + 3×[SINR,load,cap](9) = 22
_PER_UE_DIM = 22


def _slice_type(ue) -> str:
    t = str(getattr(ue, "slice_type", "eMBB") or "eMBB").upper()
    if t == "URLLC":
        return "URLLC"
    if t in ("MMTC", "MMTC"):
        return "MMTC"
    return "EMBB"


# ---------------------------------------------------------------------------
# WorkerEnv
# ---------------------------------------------------------------------------

class WorkerEnv(gym.Env):
    """
    Group-level HRL worker.

    Parameters
    ----------
    base_env : MultiGNBWrapper
        The underlying network simulation.
    group_size : int
        Number of UEs in each group (K). Default 5.
    max_candidates : int
        Number of alternative gNBs per UE (excluding serving). Default 3.
    load_max : float
        Load threshold above which overload penalty kicks in.
    w_ho : float
        Handover penalty weight.
    w_overload : float
        Overload penalty weight.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        base_env,
        group_size: int = GROUP_SIZE,
        max_candidates: int = MAX_CANDS,
        load_max: float = LOAD_MAX,
        w_ho: float = 0.1,
        w_overload: float = 0.5,
    ):
        super().__init__()

        self.base_env     = getattr(base_env, "unwrapped", base_env)
        self.group_size   = int(group_size)
        self.max_cands    = int(max_candidates)
        self.load_max     = float(load_max)
        self.w_ho         = float(w_ho)
        self.w_overload   = float(w_overload)

        self.task_ue_ids: List[int]          = []
        self.task_mode: WorkerMode           = WorkerMode.THROUGHPUT_REPAIR
        self._candidates: Dict[int, List]    = {}

        obs_dim = self.group_size * _PER_UE_DIM
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.MultiDiscrete(
            [1 + self.max_cands] * self.group_size
        )

    # ------------------------------------------------------------------
    # Task API: called by the manager before each reset/rollout
    # ------------------------------------------------------------------

    def set_task(self, ue_ids: List[int], mode: WorkerMode | int) -> None:
        """Bind this worker episode to a specific UE group and mode."""
        self.task_ue_ids = [int(uid) for uid in ue_ids[: self.group_size]]
        self.task_mode   = WorkerMode(int(mode))

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._refresh_candidates()
        return self._build_obs(), {
            "ue_ids": list(self.task_ue_ids),
            "mode":   MODE_NAMES[self.task_mode],
        }

    def step(self, action) -> Tuple[np.ndarray, float, bool, bool, dict]:
        actions = np.asarray(action, dtype=int).reshape(-1)
        # Pad to group_size and clip to valid range
        actions = np.pad(actions, (0, max(0, self.group_size - actions.size)))
        actions = np.clip(actions[: self.group_size], 0, self.max_cands)

        before = {uid: self._snapshot(uid) for uid in self.task_ue_ids}

        # --- apply handovers ---
        handover_done: Dict[int, bool] = {}
        for idx, uid in enumerate(self.task_ue_ids):
            ue = self.base_env.get_ue(uid)
            cands = self._candidates.get(uid, [])
            target = self._target_from_action(ue, int(actions[idx]), cands)
            handover_done[uid] = self._execute_handover(ue, target)

        # --- advance simulation one tick ---
        self._advance_world()

        after = {uid: self._snapshot(uid) for uid in self.task_ue_ids}
        self._refresh_candidates()

        # --- reward (eq. 24-25 of the PDF) ---
        per_ue_r = {
            uid: self._slice_reward(uid, before[uid], after[uid])
            for uid in self.task_ue_ids
        }
        n_ho = sum(1 for done in handover_done.values() if done)
        overload = self._overload_penalty()

        reward = (
            float(np.mean(list(per_ue_r.values())))
            - self.w_ho      * (n_ho / max(self.group_size, 1))
            - self.w_overload * overload
        )
        reward = float(np.clip(reward, -5.0, 5.0))

        info = {
            "per_ue_rewards":  per_ue_r,
            "handover_done":   handover_done,
            "n_handovers":     n_ho,
            "overload_penalty": float(overload),
            "mode":            MODE_NAMES[self.task_mode],
        }
        # Single-step episodes: truncated=True so the manager can loop
        return self._build_obs(), reward, False, True, info

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _build_obs(self) -> np.ndarray:
        known = {ue.id for ue in self.base_env.get_all_ues()}
        rows = []
        for uid in self.task_ue_ids[: self.group_size]:
            if uid in known:
                rows.append(self._ue_features(uid))
            else:
                rows.append(np.zeros(_PER_UE_DIM, dtype=np.float32))
        while len(rows) < self.group_size:
            rows.append(np.zeros(_PER_UE_DIM, dtype=np.float32))
        obs = np.concatenate(rows).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-1e6)

    def _ue_features(self, uid: int) -> np.ndarray:
        ue   = self.base_env.get_ue(uid)
        st   = _slice_type(ue)
        sla  = SLICE_SLA[st]

        # slice one-hot
        slice_oh = [float(st == "EMBB"), float(st == "URLLC"), float(st == "MMTC")]

        # serving radio
        serving = (
            self.base_env._get_gnb_by_id(ue.serving_gnb)
            if ue.serving_gnb is not None else None
        )
        sinr_db = (
            self.base_env._get_sinr_db(serving, ue)
            if serving is not None
            else float(getattr(self.base_env, "disconnect_sinr_db", -100.0))
        )
        load = (
            self.base_env._estimate_gnb_load(ue.serving_gnb)
            if ue.serving_gnb is not None else 1.0
        )

        step_dt = float(getattr(self.base_env, "step_dt", 1e-3))
        tput_n  = float(np.clip(ue.th  / max(sla["min_tput_bps"], 1.0), 0.0, 5.0))
        delay_s = float(ue.wait_time) * step_dt
        delay_n = float(np.clip(delay_s / max(sla["max_delay_s"], 1e-9), 0.0, 5.0))
        sinr_n  = float(np.clip(sinr_db / 30.0, -1.0, 1.0))
        outage  = float(not bool(ue.connected))
        h_u     = float(np.clip(self._recent_handovers(uid) / 10.0, 0.0, 1.0))

        # mode one-hot
        mode_oh = [0.0] * 4
        mode_oh[int(self.task_mode)] = 1.0

        base_feats = slice_oh + [tput_n, delay_n, sinr_n, float(load), outage, h_u] + mode_oh

        # candidate features (alternatives only, not serving)
        serving_id = ue.serving_gnb
        alts = [
            g for g in self._candidates.get(uid, [])
            if serving_id is None or g.id != serving_id
        ][: self.max_cands]

        cand_feats: List[float] = []
        for gnb in alts:
            c_sinr = float(self.base_env._get_sinr_db(gnb, ue))
            c_sinr_n = float(np.clip(c_sinr / 30.0, -1.0, 1.0))
            c_load   = float(self.base_env._estimate_gnb_load(gnb.id))
            c_cap    = self._est_capacity(ue, gnb, c_sinr)
            cand_feats.extend([c_sinr_n, c_load, c_cap])

        # zero-pad missing candidates
        while len(cand_feats) < MAX_CANDS * 3:
            cand_feats.extend([0.0, 1.0, 0.0])

        return np.array(base_feats + cand_feats[: MAX_CANDS * 3], dtype=np.float32)

    # ------------------------------------------------------------------
    # Reward (§6.1 of the PDF)
    # ------------------------------------------------------------------

    def _slice_reward(self, uid: int, before: dict, after: dict) -> float:
        mode = self.task_mode
        ue   = self.base_env.get_ue(uid)
        st   = _slice_type(ue)
        sla  = SLICE_SLA[st]

        if mode == WorkerMode.THROUGHPUT_REPAIR:
            delta = (after["tput"] - before["tput"]) / max(sla["min_tput_bps"], 1.0)
            return float(np.clip(delta, -1.0, 1.0))

        if mode == WorkerMode.LATENCY_PROTECT:
            # The simulator never accumulates queue delay (wait_time stays 0), so
            # we use load reduction as the proxy for delay improvement — consistent
            # with the heuristic's load-based priority score for URLLC UEs.
            return float(np.clip(before["load"] - after["load"], -1.0, 1.0))

        if mode == WorkerMode.CONNECTIVITY_RESTORE:
            return float(after["connected"]) - float(before["connected"])

        if mode == WorkerMode.LOAD_OFFLOAD:
            return float(np.clip(before["load"] - after["load"], -1.0, 1.0))

        return 0.0

    def _overload_penalty(self) -> float:
        """Sum of squared load-excess over all gNBs (eq. 26 of the PDF)."""
        return float(sum(
            max(0.0, self.base_env._estimate_gnb_load(gnb.id) - self.load_max) ** 2
            for gnb in self.base_env.gnbs
        ))

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------

    def _snapshot(self, uid: int) -> dict:
        try:
            ue = self.base_env.get_ue(uid)
        except (KeyError, AttributeError):
            return {"tput": 0.0, "delay": 0.0, "connected": 0.0, "load": 1.0}

        serving = (
            self.base_env._get_gnb_by_id(ue.serving_gnb)
            if ue.serving_gnb is not None else None
        )
        load = (
            self.base_env._estimate_gnb_load(ue.serving_gnb)
            if ue.serving_gnb is not None else 1.0
        )
        step_dt = float(getattr(self.base_env, "step_dt", 1e-3))
        return {
            "tput":      float(ue.th),
            "delay":     float(ue.wait_time) * step_dt,
            "connected": float(bool(ue.connected)),
            "load":      float(load),
        }

    # ------------------------------------------------------------------
    # Action mapping
    # ------------------------------------------------------------------

    def _target_from_action(self, ue, action: int, candidates: List):
        """
        0  → stay on serving cell
        1+ → alternative candidate (serving excluded from the index)
        """
        serving_id = getattr(ue, "serving_gnb", None)
        if action == 0:
            return self.base_env._get_gnb_by_id(serving_id)

        alts = [
            g for g in candidates
            if serving_id is None or g.id != serving_id
        ]
        if not alts:
            return self.base_env._get_gnb_by_id(serving_id)

        alt_idx = int(np.clip(action - 1, 0, len(alts) - 1))
        return alts[alt_idx]

    # ------------------------------------------------------------------
    # Handover execution
    # ------------------------------------------------------------------

    def _execute_handover(self, ue, target_gnb) -> bool:
        """Immediately move UE to target_gnb. Returns True if a HO happened."""
        current_id = getattr(ue, "serving_gnb", None)
        target_id  = None if target_gnb is None else int(target_gnb.id)

        if target_id is None or current_id == target_id:
            ue.ho_pending   = False
            ue.ho_candidate = None
            ue.ho_counter   = 0
            return False

        old_gnb = self.base_env._get_gnb_by_id(current_id) if current_id is not None else None
        if old_gnb is not None:
            old_gnb.detach_ue(ue.id)
        target_gnb.attach_ue(ue)

        ue.serving_gnb  = target_id
        ue.connected    = True
        ue.target_gnb   = target_id
        ue.ho_pending   = False
        ue.ho_candidate = None
        ue.ho_counter   = 0

        self.base_env._handover_target_counter.setdefault(ue.id, {}).clear()
        self.base_env._prev_serving_gnb[ue.id] = self.base_env._last_serving_gnb.get(ue.id)
        self.base_env._last_serving_gnb[ue.id] = current_id
        self.base_env.handover_events.append({
            "step":    int(getattr(self.base_env, "_step_count", 0)),
            "ue_id":   int(ue.id),
            "from_gnb": -1 if current_id is None else int(current_id),
            "to_gnb":  int(target_id),
        })
        if hasattr(self.base_env, "_invalidate_metric_caches"):
            self.base_env._invalidate_metric_caches()
        return True

    # ------------------------------------------------------------------
    # World advance
    # ------------------------------------------------------------------

    def _advance_world(self) -> None:
        self.base_env._step_count += 1
        self.base_env._advance_gnbs()
        self.base_env._advance_mobility()
        self.base_env._run_radio_substeps()
        self.base_env._refresh_control_batch()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _refresh_candidates(self) -> None:
        self._candidates = {}
        for uid in self.task_ue_ids:
            try:
                ue = self.base_env.get_ue(uid)
                self._candidates[uid] = self.base_env.get_candidate_gnbs(
                    ue, top_k=self.max_cands
                )
            except (KeyError, AttributeError):
                self._candidates[uid] = []

    def _est_capacity(self, ue, gnb, sinr_db: float) -> float:
        """Normalised Shannon capacity [0, 1] where 1 ≈ 100 Mbps (100 PRBs, peak SE)."""
        if gnb is None or not np.isfinite(sinr_db):
            return 0.0
        prbs   = max(int(getattr(gnb, "n_prbs", 1)), 1)
        sinr_l = max(10.0 ** (sinr_db / 10.0), 1e-6)
        se     = float(np.clip(np.log2(1.0 + sinr_l), 0.0, 8.0))
        cap_bps = prbs * 180e3 * se          # bps: subcarrier_bw × SE
        return float(np.clip(cap_bps / 100e6, 0.0, 1.0))

    def _recent_handovers(self, uid: int) -> int:
        events = getattr(self.base_env, "handover_events", [])
        step   = int(getattr(self.base_env, "_step_count", 0))
        return sum(
            1 for e in events
            if e.get("ue_id") == uid and step - e.get("step", -1000) <= 20
        )
