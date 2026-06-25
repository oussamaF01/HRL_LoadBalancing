#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Candidate-gNB reassociation heuristic for a selected UE group.

The manager decides which UEs matter. This heuristic decides, for each selected
UE, whether one of its candidate gNBs is better than the current serving gNB and
applies the beneficial reassociation directly to the network state.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


class CandidateReassociationHeuristic:
    def __init__(
        self,
        base_env,
        max_candidates: int = 3,
        min_improvement: float = 0.0,
        load_weight: float = 0.45,
        sinr_weight: float = 0.35,
        capacity_weight: float = 0.20,
        outage_bonus: float = 1.0,
        recent_ho_penalty: float = 0.05,
    ):
        self.base_env = getattr(base_env, "unwrapped", base_env)
        self.max_candidates = int(max_candidates)
        self.min_improvement = float(min_improvement)
        self.load_weight = float(load_weight)
        self.sinr_weight = float(sinr_weight)
        self.capacity_weight = float(capacity_weight)
        self.outage_bonus = float(outage_bonus)
        self.recent_ho_penalty = float(recent_ho_penalty)

    def apply(self, ue_ids_or_ues: Iterable) -> Dict:
        """
        Evaluate candidates for each selected UE and update serving gNBs.

        Parameters
        ----------
        ue_ids_or_ues:
            Iterable of UE ids or UE objects selected by the manager.

        Returns
        -------
        dict
            Per-UE candidate diagnostics and executed handover counts.
        """
        moves = []
        feasibility_hints = {}

        for item in ue_ids_or_ues:
            ue = self._resolve_ue(item)
            if ue is None:
                continue

            target, score, candidates = self.best_target(ue)
            current_id = getattr(ue, "serving_gnb", None)
            target_id = None if target is None else int(target.id)
            feasibility_hints[int(ue.id)] = self.feasibility(ue)

            moved = False
            if (
                target is not None
                and target_id != current_id
                and score > self.min_improvement
            ):
                moved = self.execute_handover(ue, target)

            moves.append({
                "ue_id": int(ue.id),
                "from_gnb": -1 if current_id is None else int(current_id),
                "to_gnb": -1 if target_id is None else int(target_id),
                "score": float(score),
                "moved": bool(moved),
                "candidates": candidates,
            })

        return {
            "moves": moves,
            "n_attempted_moves": int(sum(1 for row in moves if row["to_gnb"] >= 0)),
            "n_executed_moves": int(sum(1 for row in moves if row["moved"])),
            "feasibility_hints": feasibility_hints,
        }

    def best_target(self, ue) -> Tuple[Optional[object], float, List[Dict]]:
        serving = self.base_env._get_gnb_by_id(getattr(ue, "serving_gnb", None))
        best_target = serving
        best_score = 0.0
        rows = []

        for gnb in self.base_env.get_candidate_gnbs(ue, top_k=self.max_candidates):
            if serving is not None and gnb.id == serving.id:
                continue

            score = self.candidate_score(ue, gnb)
            sinr = self._candidate_sinr(ue, gnb)
            load = float(self.base_env._estimate_gnb_load(gnb.id))
            row = {
                "gnb_id": int(gnb.id),
                "score": float(score),
                "sinr_db": float(sinr),
                "load": float(load),
                "capacity": float(self._est_capacity(gnb, sinr)),
            }
            rows.append(row)

            if score > best_score:
                best_target = gnb
                best_score = score

        rows.sort(key=lambda row: row["score"], reverse=True)
        return best_target, float(best_score), rows

    def candidate_score(self, ue, gnb) -> float:
        current_sinr = self._serving_sinr(ue)
        target_sinr = self._candidate_sinr(ue, gnb)
        if not np.isfinite(target_sinr):
            return 0.0

        current_load = self._serving_load(ue)
        target_load = float(self.base_env._estimate_gnb_load(gnb.id))
        load_gain = current_load - target_load
        sinr_gain = max((target_sinr - current_sinr) / 30.0, 0.0)
        capacity = self._est_capacity(gnb, target_sinr)
        outage = self.outage_bonus * float(not bool(getattr(ue, "connected", True)))
        pingpong = self.recent_ho_penalty * min(float(self._recent_handovers(ue)), 5.0)

        return float(
            self.load_weight * load_gain
            + self.sinr_weight * sinr_gain
            + self.capacity_weight * capacity
            + outage
            - pingpong
        )

    def feasibility(self, ue) -> float:
        _target, score, _rows = self.best_target(ue)
        return float(np.clip(0.5 + score, 0.0, 1.0))

    def execute_handover(self, ue, target_gnb) -> bool:
        current_id = getattr(ue, "serving_gnb", None)
        target_id = None if target_gnb is None else int(target_gnb.id)

        if target_id is None or current_id == target_id:
            return False

        old_gnb = self.base_env._get_gnb_by_id(current_id) if current_id is not None else None
        if old_gnb is not None:
            old_gnb.detach_ue(ue.id)
        target_gnb.attach_ue(ue)

        ue.serving_gnb = target_id
        ue.connected = True
        ue.target_gnb = target_id
        ue.ho_pending = False
        ue.ho_candidate = None
        ue.ho_counter = 0

        self.base_env._handover_target_counter.setdefault(ue.id, {}).clear()
        self.base_env._prev_serving_gnb[ue.id] = self.base_env._last_serving_gnb.get(ue.id)
        self.base_env._last_serving_gnb[ue.id] = current_id
        self.base_env.handover_events.append({
            "step": int(getattr(self.base_env, "_step_count", 0)),
            "ue_id": int(ue.id),
            "from_gnb": -1 if current_id is None else int(current_id),
            "to_gnb": int(target_id),
        })
        return True

    def _resolve_ue(self, item):
        if hasattr(item, "id") and hasattr(item, "serving_gnb"):
            return item
        try:
            return self.base_env.get_ue(int(item))
        except (KeyError, TypeError, ValueError, AttributeError):
            return None

    def _serving_load(self, ue) -> float:
        serving = getattr(ue, "serving_gnb", None)
        if serving is None:
            return 1.0
        return float(self.base_env._estimate_gnb_load(serving))

    def _serving_sinr(self, ue) -> float:
        serving = self.base_env._get_gnb_by_id(getattr(ue, "serving_gnb", None))
        if serving is None:
            return float(getattr(self.base_env, "disconnect_sinr_db", -100.0))
        sinr = float(self.base_env._get_sinr_db(serving, ue))
        return sinr if np.isfinite(sinr) else float(getattr(self.base_env, "disconnect_sinr_db", -100.0))

    def _candidate_sinr(self, ue, gnb) -> float:
        try:
            return float(self.base_env._get_sinr_db(gnb, ue))
        except Exception:
            return float(getattr(self.base_env, "disconnect_sinr_db", -100.0))

    def _est_capacity(self, gnb, sinr_db: float) -> float:
        if gnb is None or not np.isfinite(sinr_db):
            return 0.0
        prbs = max(int(getattr(gnb, "n_prbs", 1)), 1)
        sinr_l = max(10.0 ** (sinr_db / 10.0), 1e-6)
        se = float(np.clip(np.log2(1.0 + sinr_l), 0.0, 8.0))
        cap_bps = prbs * 180e3 * se
        return float(np.clip(cap_bps / 100e6, 0.0, 1.0))

    def _recent_handovers(self, ue) -> int:
        events = getattr(self.base_env, "handover_events", [])
        step = int(getattr(self.base_env, "_step_count", 0))
        return sum(
            1 for event in events
            if int(event.get("ue_id", -1)) == int(ue.id)
            and step - int(event.get("step", -10_000)) <= 20
        )
