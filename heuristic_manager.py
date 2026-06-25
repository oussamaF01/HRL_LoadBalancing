#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rule-based heuristic manager (§4.3 Option A of the PDF).

Scores every active UE on four priority dimensions, determines the dominant
intervention mode, and returns the top-K most problematic UEs for that mode.

Usage
-----
    from heuristic_manager import HeuristicManager
    from worker_env import WorkerEnv

    manager = HeuristicManager(base_env, group_size=5)
    worker  = WorkerEnv(base_env, group_size=5)

    ue_ids, mode = manager.select()
    worker.set_task(ue_ids, mode)
    obs, info = worker.reset()
    obs, reward, terminated, truncated, info = worker.step(action)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from worker_env import SLICE_SLA, LOAD_MAX, WorkerMode


def _slice_type(ue) -> str:
    t = str(getattr(ue, "slice_type", "eMBB") or "eMBB").upper()
    if t == "URLLC":
        return "URLLC"
    if t in ("MMTC",):
        return "MMTC"
    return "EMBB"


class HeuristicManager:
    """
    Priority-score manager (eq. 11-14 of the PDF).

    Priority scores per UE:
        eMBB  → throughput deficit:  max(0, T_target - T_u) / T_target
        URLLC → latency excess:      max(0, D_u - D_target) / D_target
        mMTC  → outage indicator:    1[disconnected]
        any   → load excess:         max(0, L_serv - L_max) / (1 - L_max)

    The dominant mode is the one with the highest mean priority across all UEs.
    The top-K UEs are selected by their score under that dominant mode.
    """

    def __init__(
        self,
        base_env,
        group_size: int = 5,
        load_max: float = LOAD_MAX,
    ):
        self.base_env   = getattr(base_env, "unwrapped", base_env)
        self.group_size = int(group_size)
        self.load_max   = float(load_max)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select(self) -> Tuple[List[int], WorkerMode]:
        """
        Returns
        -------
        ue_ids : List[int]
            IDs of the top-K most problematic UEs for the dominant mode.
        mode : WorkerMode
            The dominant intervention mode.
        """
        ues = self.base_env.get_all_ues()
        if not ues:
            return [], WorkerMode.THROUGHPUT_REPAIR

        per_ue      = [self._score_ue(ue) for ue in ues]
        slice_types = [_slice_type(ue) for ue in ues]

        # Dominant mode: each slice-specific mode is averaged over its own UE population
        # only, so it isn't diluted by zeros from UEs of other slice types.
        # LOAD_OFFLOAD applies to all UEs and is averaged globally.
        _MODE_SLICE: Dict[WorkerMode, str] = {
            WorkerMode.THROUGHPUT_REPAIR:    "EMBB",
            WorkerMode.LATENCY_PROTECT:      "URLLC",
            WorkerMode.CONNECTIVITY_RESTORE: "MMTC",
        }
        mode_means: Dict[WorkerMode, float] = {}
        for mode in WorkerMode:
            if mode in _MODE_SLICE:
                relevant = [
                    s[mode] for s, st in zip(per_ue, slice_types)
                    if st == _MODE_SLICE[mode]
                ]
                mode_means[mode] = float(np.mean(relevant)) if relevant else 0.0
            else:
                vals = [s[mode] for s in per_ue]
                mode_means[mode] = float(np.mean(vals)) if vals else 0.0
        dominant_mode = max(mode_means, key=mode_means.get)

        # Rank UEs by their score under the dominant mode
        ranked = sorted(
            zip(per_ue, ues),
            key=lambda x: x[0][dominant_mode],
            reverse=True,
        )
        top_k_ids = [ue.id for _, ue in ranked[: self.group_size]]

        return top_k_ids, dominant_mode

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def score_all(self) -> List[dict]:
        """Return full score breakdown for every active UE (useful for logging)."""
        ues = self.base_env.get_all_ues()
        rows = []
        for ue in ues:
            s = self._score_ue(ue)
            rows.append({
                "ue_id":      ue.id,
                "slice_type": _slice_type(ue),
                "throughput_repair":    round(s[WorkerMode.THROUGHPUT_REPAIR],    4),
                "latency_protect":      round(s[WorkerMode.LATENCY_PROTECT],      4),
                "connectivity_restore": round(s[WorkerMode.CONNECTIVITY_RESTORE], 4),
                "load_offload":         round(s[WorkerMode.LOAD_OFFLOAD],         4),
            })
        return rows

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _score_ue(self, ue) -> Dict[WorkerMode, float]:
        st  = _slice_type(ue)
        sla = SLICE_SLA[st]

        tput_target  = sla["min_tput_bps"]
        load = (
            self.base_env._estimate_gnb_load(ue.serving_gnb)
            if ue.serving_gnb is not None else 1.0
        )

        # Normalised priority scores in [0, ∞)
        p_tput = max(0.0, (tput_target - float(ue.th)) / max(tput_target, 1.0))
        p_conn  = float(not bool(ue.connected))
        p_load  = max(
            0.0,
            (float(load) - self.load_max) / max(1.0 - self.load_max, 1e-3),
        )
        # LATENCY_PROTECT uses cell load as a delay proxy for URLLC UEs.
        # The base simulator keeps wait_time=0 (scheduler always serves in 1 slot),
        # so actual queuing delay is never measured.  Cell congestion (high load) is
        # the best available signal that URLLC packets are at risk of missing their SLA.
        p_delay = p_load if st == "URLLC" else 0.0

        # Each mode uses only the relevant metric for the UE's slice.
        # Load-offload applies to all slices.
        return {
            WorkerMode.THROUGHPUT_REPAIR:    p_tput  if st == "EMBB"  else 0.0,
            WorkerMode.LATENCY_PROTECT:      p_delay,
            WorkerMode.CONNECTIVITY_RESTORE: p_conn  if st == "MMTC"  else 0.0,
            WorkerMode.LOAD_OFFLOAD:         p_load,
        }
