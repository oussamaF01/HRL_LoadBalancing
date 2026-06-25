#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import math
from pathlib import Path

import gymnasium as gym
import numpy as np

from slice_ran import UE, CBR
from traffic_generators import CbrSource


class MultiGNBWrapper(gym.Env):
    """
    Multi-gNB world wrapper for UE reassociation / traffic steering.

    The wrapper owns environment dynamics: mobility, attachment, radio/SINR,
    traffic queues, service, handover execution, observations, and diagnostics.
    Worker-level training rewards live in WorkerReassociationEnv. The old
    direct reassociation reward is still available with reward_mode="legacy"
    for older PPO experiments that train directly on this wrapper.

    Base per-UE observation size = 42:
    [
        ue_x, ue_y, ue_vx, ue_vy, ue_speed, ue_queue, ue_th,
        ue_is_eMBB, ue_is_mMTC, ue_is_URLLC,

        serving_sinr, serving_load, serving_dist, serving_approach,
        serving_p_embb, serving_p_mmtc, serving_p_urllc, serving_match,

        cand1_sinr, cand1_load, cand1_dist, cand1_approach,
        cand1_p_embb, cand1_p_mmtc, cand1_p_urllc, cand1_match,

        cand2_sinr, cand2_load, cand2_dist, cand2_approach,
        cand2_p_embb, cand2_p_mmtc, cand2_p_urllc, cand2_match,

        cand3_sinr, cand3_load, cand3_dist, cand3_approach,
        cand3_p_embb, cand3_p_mmtc, cand3_p_urllc, cand3_match
    ]

    When control_top_k > 1, the environment selects the worst K UEs,
    processes them sequentially inside one env step, and returns the
    stacked observation of those K UEs. Missing slots are zero-padded.
    The action space becomes MultiDiscrete([1 + max_candidates] * K),
    where each component corresponds to one selected UE in ranked order.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        gnb_list: List,
        handover_hysteresis: float = 0.05,
        handover_ttt: int = 3,
        outage_penalty: float = 1.0,
        handover_penalty: float = 0.1,
        use_mean_gnb_reward: bool = True,
        verbose: bool = False,
        step_dt: float = 1e-3,
        mobility_dt: Optional[float] = None,
        radio_substeps: int = 1,
        max_candidates: int = 3,
        max_episode_steps: int = 100,
        reward_mode: str = "none",
        alpha: float = 0.7,
        w_th: float = 1.0,
        w_q: float = 1.0,
        w_d: float = 1.0,
        w_ho: float = 1.0,
        w_pp: float = 1.0,
        w_sla: float = 1.0,
        w_out: float = 2.0,
        w_imb: float = 1.0,
        control_top_k: int = 5,
        disconnect_sinr_db: float = -100.0,
        degradation_zones=None,
        use_sumo_mobility: bool = False,
        sumo_config_path: str = "scenario/mobility/sim.sumocfg",
        sumo_binary: str = "sumo",
        sumo_port: int = 8813,
        sumo_auto_add_ues: bool = True,
        sumo_vehicle_slice_type: str = "eMBB",
        sumo_person_slice_type: str = "URLLC",
    ):
        super().__init__()

        if not gnb_list:
            raise ValueError("gnb_list must contain at least one gNB")

        self.gnbs = list(gnb_list)
        self.n_gnbs = len(self.gnbs)
        self.history = []

        # World bounds computed from gNB layout
        xs = [float(gnb.x) for gnb in self.gnbs]
        ys = [float(gnb.y) for gnb in self.gnbs]
        rs = [float(getattr(gnb, "coverage_radius", 0.0)) for gnb in self.gnbs]

        margin = 100.0
        self.x_min = min(x - r for x, r in zip(xs, rs)) - margin
        self.x_max = max(x + r for x, r in zip(xs, rs)) + margin
        self.y_min = min(y - r for y, r in zip(ys, rs)) - margin
        self.y_max = max(y + r for y, r in zip(ys, rs)) + margin

        self.handover_hysteresis = float(handover_hysteresis)
        self.handover_ttt = int(handover_ttt)
        self.outage_penalty = float(outage_penalty)
        self.handover_penalty = float(handover_penalty)
        self.use_mean_gnb_reward = bool(use_mean_gnb_reward)
        self.verbose = bool(verbose)
        self.step_dt = float(step_dt)
        self.mobility_dt = float(self.step_dt if mobility_dt is None else mobility_dt)
        self.radio_substeps = max(1, int(radio_substeps))
        self.max_candidates = int(max_candidates)
        self.max_episode_steps = int(max_episode_steps)
        self.control_top_k = max(1, int(control_top_k))
        self.disconnect_sinr_db = float(disconnect_sinr_db)
        self.reward_mode = str(reward_mode).lower()
        if self.reward_mode not in {"none", "legacy"}:
            raise ValueError("reward_mode must be 'none' or 'legacy'")

        # Legacy direct-PPO reward weights. Worker training does not use these.
        self.alpha = float(alpha)
        self.w_th = float(w_th)
        self.w_q = float(w_q)
        self.w_d = float(w_d)
        self.w_ho = float(w_ho)
        self.w_pp = float(w_pp)
        self.w_sla = float(w_sla)
        self.w_out = float(w_out)
        self.w_imb = float(w_imb)
        self.degradation_zones = list(degradation_zones or [])
        self.per_ue_obs_dim = 38
        self.use_sumo_mobility = bool(use_sumo_mobility)
        self.sumo_config_path = str(sumo_config_path)
        self.sumo_binary = str(sumo_binary)
        self.sumo_port = int(sumo_port)
        self.sumo_auto_add_ues = bool(sumo_auto_add_ues)
        self.sumo_vehicle_slice_type = str(sumo_vehicle_slice_type)
        self.sumo_person_slice_type = str(sumo_person_slice_type)
        self.sumo_label = f"multignb_{id(self)}"
        self.sumo = None
        self._sumo_entity_to_ue_id: Dict[str, int] = {}
        self.use_mcs_scheduler = True
        self._pf_scheduler = None
        self._mcs_codeset = None
        self._fading_samples = None
        self._fading_users: Dict[int, Dict[str, int]] = {}
        self._last_scheduler_mode = "mcs_pf_csv_fading"

        self.action_space = gym.spaces.MultiDiscrete(
            [1 + self.max_candidates] * self.control_top_k
        )

        self.observation_space = gym.spaces.Box(
            low=-1e9,
            high=1e9,
            shape=(self.per_ue_obs_dim * self.control_top_k,),
            dtype=np.float32,
        )

        self._rng = np.random.default_rng()
        self._next_ue_id = 0
        self._ues: Dict[int, UE] = {}
        self._current_control_ue_id: Optional[int] = None
        self._current_control_ue_ids: List[int] = []
        self._step_count = 0

        self._handover_target_counter: Dict[int, Dict[int, int]] = {}
        self._last_serving_gnb: Dict[int, Optional[int]] = {}
        self._prev_serving_gnb: Dict[int, Optional[int]] = {}

        self._last_candidates: List[int] = []
        self._last_candidate_map: Dict[int, List[int]] = {}
        self._last_info: Dict = {}
        self._last_reward_breakdown: Dict = {}
        self.handover_events: List[Dict] = []

    def _environment_loss_db(self, ue) -> float:
        loss = 0.0

        for zone in self.degradation_zones:
            dx = float(ue.x) - float(zone["x"])
            dy = float(ue.y) - float(zone["y"])
            dist = math.sqrt(dx * dx + dy * dy)

            if dist <= float(zone["radius"]):
                loss += float(zone.get("loss_db", 0.0))

        return loss
    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def _encode_ue_slice_type(self, ue: UE) -> List[float]:
        slice_type = getattr(ue, "slice_type", None)
        return [
            1.0 if slice_type == "eMBB" else 0.0,
            1.0 if slice_type == "mMTC" else 0.0,
            1.0 if slice_type == "URLLC" else 0.0,
        ]

    def _apply_world_bounds(self, ue: UE):
        if ue.x < self.x_min:
            ue.x = self.x_min
            ue.vx = abs(ue.vx)
        elif ue.x > self.x_max:
            ue.x = self.x_max
            ue.vx = -abs(ue.vx)

        if ue.y < self.y_min:
            ue.y = self.y_min
            ue.vy = abs(ue.vy)
        elif ue.y > self.y_max:
            ue.y = self.y_max
            ue.vy = -abs(ue.vy)

    def _get_gnb_priority_features(self, gnb, ue: UE) -> List[float]:
        if gnb is None:
            return [1.0, 1.0, 1.0, 1.0]

        p_embb = float(gnb.get_slice_priority("eMBB"))
        p_mmtc = float(gnb.get_slice_priority("mMTC"))
        p_urllc = float(gnb.get_slice_priority("URLLC"))
        match = float(gnb.get_slice_match_score(ue))

        return [p_embb, p_mmtc, p_urllc, match]

    def _compute_network_load_std(self) -> float:
        if self.n_gnbs <= 1:
            return 0.0

        loads = np.array(
            [self._clip01(self._estimate_gnb_load(gnb.id)) for gnb in self.gnbs],
            dtype=float,
        )

        if loads.size == 0:
            return 0.0

        return float(np.std(loads))

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.history = []
        self._step_count = 0
        self._current_control_ue_id = None
        self._current_control_ue_ids = []
        self._last_candidates = []
        self._last_candidate_map = {}
        self._last_info = {}
        self._last_reward_breakdown = {}
        self._sumo_entity_to_ue_id = {}
        self._fading_users = {}

        for gnb in self.gnbs:
            if hasattr(gnb, "reset"):
                gnb.reset()

        for ue in self._ues.values():
            ue.queue = 0
            ue.th = 0.0
            ue.bits = 0
            ue.scheduled_bits = 0
            ue.new_bits = 0
            ue.dropped_bits = 0
            ue.dropped_bits_step = 0
            ue.total_bits_arrived = 0
            ue.total_bits_dropped = 0
            ue.wait_time = 0
            ue.snr = 0
            ue.e_snr = 0
            ue.sinr = 0
            ue.e_sinr = 0
            ue.prbs = 0
            ue.p = 0
            ue.connected = True
            ue.target_gnb = None
            ue.ho_pending = False
            ue.ho_candidate = None
            ue.ho_counter = 0
            ue.serving_power_dbm = -100.0
            ue.interference_dbm = -100.0
            ue.noise_dbm = -100.0

            best = self._find_best_gnb_for_ue(ue)
            ue.serving_gnb = best.id if best is not None else None
            ue.connected = ue.serving_gnb is not None

            self._ues[ue.id] = ue

            if best is not None:
                best.attach_ue(ue)

            self._handover_target_counter[ue.id] = {}
            self._last_serving_gnb[ue.id] = ue.serving_gnb
            self._prev_serving_gnb[ue.id] = None

        if self.use_sumo_mobility:
            self._restart_sumo_mobility()
            self._sync_sumo_mobility(advance=False)

        self._simulate_radio_and_service()
        self._refresh_control_batch()

        obs = self._get_observation_for_current_batch()
        if not np.all(np.isfinite(obs)):
            raise ValueError(f"Non-finite observation detected in reset: {obs}")

        info = self._build_info(per_gnb_rewards=[0.0] * self.n_gnbs)
        self._last_info = info
        return obs, info

    def close(self):
        if self.sumo is not None:
            self.sumo.close()
            self.sumo = None
        super().close()

    def step(self, action):
        self._step_count += 1

        per_gnb_rewards = self._advance_gnbs()
        mobility_already_advanced = False

        if not self._ues and self.use_sumo_mobility:
            self._sync_sumo_mobility(advance=True)
            mobility_already_advanced = bool(self._ues)

        if not self._ues:
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            reward = 0.0
            terminated = False
            truncated = self._step_count >= self.max_episode_steps
            info = self._build_info(per_gnb_rewards=per_gnb_rewards)
            self._last_info = info
            return obs, reward, terminated, truncated, info

        # --------------------------------------------------------------
        # 1) Advance mobility once per environment/decision step.
        #    Radio traffic/service runs later at the finer step_dt scale.
        # --------------------------------------------------------------
        if not mobility_already_advanced:
            self._advance_mobility()

        # --------------------------------------------------------------
        # 2) Select top-K UEs for reassociation decisions
        # --------------------------------------------------------------
        selected_ids = self._pick_topk_control_ues(self.control_top_k)
        self._current_control_ue_ids = list(selected_ids)
        self._current_control_ue_id = selected_ids[0] if selected_ids else None

        action_list = self._normalize_action_batch(action, len(selected_ids))

        acted_ue_ids: List[int] = []
        requested_target_ids: List[Optional[int]] = []
        serving_before: List[Optional[int]] = []
        serving_after: List[Optional[int]] = []
        processed_candidates: Dict[int, List[int]] = {}

        handover_done_map: Dict[int, bool] = {}
        pingpong_map: Dict[int, bool] = {}

        # --------------------------------------------------------------
        # 3) Apply top-K handover decisions sequentially
        #    BUT do NOT simulate service yet
        # --------------------------------------------------------------
        for local_idx, ue_id in enumerate(selected_ids):
            if ue_id not in self._ues:
                continue

            ue = self._ues[ue_id]
            acted_ue_ids.append(ue_id)

            candidates = self.get_candidate_gnbs(ue, top_k=self.max_candidates)
            processed_candidates[ue_id] = [g.id for g in candidates]

            current_id = ue.serving_gnb
            chosen_action = action_list[local_idx] if local_idx < len(action_list) else 0
            target_gnb = self._interpret_action_for_ue(chosen_action, ue, candidates)
            requested_target_id = None if target_gnb is None else target_gnb.id

            handover_done = self._apply_handover_logic(ue, target_gnb)
            final_id = ue.serving_gnb

            if handover_done and current_id != final_id:
                old_gnb = self._get_gnb_by_id(current_id) if current_id is not None else None
                new_gnb = self._get_gnb_by_id(final_id) if final_id is not None else None

                if old_gnb is not None:
                    old_gnb.detach_ue(ue.id)

                if new_gnb is not None:
                    new_gnb.attach_ue(ue)

            ue.connected = final_id is not None

            handover_done_map[ue_id] = handover_done
            pingpong_map[ue_id] = self._is_ping_pong(ue)

            requested_target_ids.append(requested_target_id)
            serving_before.append(current_id)
            serving_after.append(final_id)

        # --------------------------------------------------------------
        # 4) Simulate radio traffic/service after all HO decisions.
        #    With radio_substeps > 1, one decision step contains many
        #    radio ticks, e.g. 1000 x 1 ms inside one SUMO second.
        # --------------------------------------------------------------
        self._run_radio_substeps()

        # --------------------------------------------------------------
        # 5) Optional direct-wrapper reward.
        #
        # Worker training should use WorkerReassociationEnv's reward instead.
        # This wrapper defaults to a neutral reward so it can act as the
        # training world/simulator without mixing in an older objective.
        # --------------------------------------------------------------
        reward_items: List[float] = []
        reward_breakdowns: Dict[int, Dict] = {}

        if self.reward_mode == "legacy":
            for ue_id in selected_ids:
                if ue_id not in self._ues:
                    continue

                ue = self._ues[ue_id]
                final_id = ue.serving_gnb

                reward_i = self.compute_reassociation_reward(
                    ue=ue,
                    target_gnb=self._get_gnb_by_id(final_id) if final_id is not None else None,
                    handover_done=handover_done_map.get(ue_id, False),
                    pingpong=pingpong_map.get(ue_id, False),
                )
                reward_items.append(float(reward_i))
                reward_breakdowns[ue_id] = dict(self._last_reward_breakdown)

        reward = float(np.mean(reward_items)) if reward_items else 0.0

        # --------------------------------------------------------------
        # 6) Refresh next control batch
        # --------------------------------------------------------------
        self._refresh_control_batch()

        obs = self._get_observation_for_current_batch()

        if not np.all(np.isfinite(obs)):
            raise ValueError(f"Non-finite observation detected in step: {obs}")

        terminated = False
        truncated = self._step_count >= int(self.max_episode_steps)

        info = self._build_info(per_gnb_rewards=per_gnb_rewards)
        info["acted_ue_ids"] = acted_ue_ids
        info["requested_target_gnbs"] = requested_target_ids
        info["serving_gnb_before"] = serving_before
        info["serving_gnb_after"] = serving_after
        info["selected_control_ue_ids"] = list(selected_ids)
        info["next_control_ue_ids"] = list(self._current_control_ue_ids)
        info["reward_mode"] = self.reward_mode
        info["per_ue_rewards"] = reward_items
        info["per_ue_reward_breakdowns"] = reward_breakdowns
        info["candidate_map"] = processed_candidates

        if selected_ids:
            first_ue = selected_ids[0]
            info["acted_ue_id"] = first_ue
            info["next_control_ue_id"] = (
                self._current_control_ue_ids[0] if self._current_control_ue_ids else None
            )
            info["last_action_candidates"] = processed_candidates.get(first_ue, [])
            self._last_candidates = processed_candidates.get(first_ue, [])

        self._last_candidate_map = processed_candidates
        self._last_info = info
        self._log_step(float(reward), acted_ue_id=acted_ue_ids[0] if acted_ue_ids else None)

        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    # UE prioritization
    # ------------------------------------------------------------------
    def _compute_ue_badness(self, ue: UE) -> float:
        score = 0.0

        if not ue.connected or ue.serving_gnb is None:
            score += 1e6

        if ue.ho_pending:
            score += 5e3

        sinr = float(ue.e_sinr) if np.isfinite(ue.e_sinr) else self.disconnect_sinr_db
        score += max(0.0, 20.0 - sinr) * 50.0

        score += float(ue.queue) * 1e-3
        score += float(ue.wait_time) * 10.0
        score += max(0.0, 1e6 - float(ue.th)) * 1e-5

        return score

    def _pick_topk_control_ues(self, k: int = 5) -> List[int]:
        if not self._ues:
            return []
        ranked = sorted(self._ues.values(), key=self._compute_ue_badness, reverse=True)
        return [ue.id for ue in ranked[: min(max(1, k), len(ranked))]]

    def _refresh_control_batch(self):
        self._current_control_ue_ids = self._pick_topk_control_ues(self.control_top_k)
        self._current_control_ue_id = (
            self._current_control_ue_ids[0] if self._current_control_ue_ids else None
        )

    def _normalize_action_batch(self, action, n_selected: int) -> List[int]:
        if n_selected <= 0:
            return []

        if np.isscalar(action) or isinstance(action, (int, np.integer)):
            chosen = int(action)
            return [chosen] * n_selected

        arr = np.asarray(action).reshape(-1)
        if arr.size == 0:
            return [0] * n_selected

        out = [int(x) for x in arr[:n_selected]]

        if len(out) < n_selected:
            pad_val = out[-1] if out else 0
            out.extend([pad_val] * (n_selected - len(out)))

        max_a = self.max_candidates
        out = [int(np.clip(a, 0, max_a)) for a in out]
        return out

    def _log_step(self, reward: float, acted_ue_id: Optional[int] = None):
        row = {
            "step": int(self._step_count),
            "acted_ue_id": acted_ue_id,
            "current_control_ue_ids": list(self._current_control_ue_ids),
            "reward": float(reward),
            "n_connected_ues": int(sum(1 for ue in self._ues.values() if ue.connected)),
            "n_disconnected_ues": int(sum(1 for ue in self._ues.values() if not ue.connected)),
        }

        for ue in self._ues.values():
            row[f"ue{ue.id}_x"] = float(ue.x)
            row[f"ue{ue.id}_y"] = float(ue.y)
            row[f"ue{ue.id}_serving_gnb"] = -1 if ue.serving_gnb is None else int(ue.serving_gnb)
            row[f"ue{ue.id}_sinr"] = float(ue.e_sinr if np.isfinite(ue.e_sinr) else self.disconnect_sinr_db)
            row[f"ue{ue.id}_throughput"] = float(ue.th)
            row[f"ue{ue.id}_queue"] = float(ue.queue)
            row[f"ue{ue.id}_connected"] = int(bool(ue.connected))
            row[f"ue{ue.id}_handover_pending"] = int(bool(ue.ho_pending))

        self.history.append(row)

    # ------------------------------------------------------------------
    # Mobility
    # ------------------------------------------------------------------
    def _advance_mobility(self):
        if self.use_sumo_mobility:
            self._sync_sumo_mobility(advance=True)
        else:
            for tracked_ue in self._ues.values():
                tracked_ue.update_position(self.mobility_dt)
                self._apply_world_bounds(tracked_ue)

    def _advance_traffic_one_substep(self):
        for tracked_ue in self._ues.values():
            tracked_ue.traffic_step()

    def _update_delay_after_service(self):
        """Update backlog delay after packet service, not immediately after arrivals."""
        for tracked_ue in self._ues.values():
            if tracked_ue.queue > 0:
                tracked_ue.wait_time += 1
            else:
                tracked_ue.wait_time = 0

    def _run_radio_substeps(self):
        for _ in range(self.radio_substeps):
            self._advance_traffic_one_substep()
            self._simulate_radio_and_service()
            self._update_delay_after_service()

    def _advance_mobility_and_traffic(self):
        """Compatibility helper for older callers.

        New code should call _advance_mobility() and _run_radio_substeps()
        separately so handover decisions happen between movement and service.
        This compatibility path runs one complete traffic/service tick so the
        delay counter is still updated after transmission.
        """
        self._advance_mobility()
        self._advance_traffic_one_substep()
        self._simulate_radio_and_service()
        self._update_delay_after_service()

    def _restart_sumo_mobility(self):
        if self.sumo is not None:
            self.sumo.close()

        from sumo_wrapper import SumoMobilityWrapper

        self.sumo = SumoMobilityWrapper(
            config_path=self.sumo_config_path,
            sumo_binary=self.sumo_binary,
            port=self.sumo_port,
            label=self.sumo_label,
        )
        self.sumo.start()

    def _sync_sumo_mobility(self, advance: bool):
        if self.sumo is None or not getattr(self.sumo, "started", False):
            self._restart_sumo_mobility()

        mobility = self.sumo.step() if advance else self.sumo.get_mobility_state()
        entities = []

        for sumo_id, data in mobility.get("vehicles", {}).items():
            entities.append((str(sumo_id), "vehicle", self.sumo_vehicle_slice_type, data))

        for sumo_id, data in mobility.get("persons", {}).items():
            entities.append((str(sumo_id), "person", self.sumo_person_slice_type, data))

        seen_sumo_ids = set()
        for sumo_id, entity_type, slice_type, data in entities:
            seen_sumo_ids.add(sumo_id)
            ue_id = self._ue_id_for_sumo_entity(sumo_id, entity_type, slice_type, data)
            if ue_id is None or ue_id not in self._ues:
                continue

            ue = self._ues[ue_id]
            old_x = float(ue.x)
            old_y = float(ue.y)
            ue.x = float(data["x"])
            ue.y = float(data["y"])

            speed = float(data.get("speed", 0.0) or 0.0)
            angle = data.get("angle")
            if angle is None:
                dt = max(float(self.mobility_dt), 1e-9)
                ue.vx = (ue.x - old_x) / dt
                ue.vy = (ue.y - old_y) / dt
            else:
                theta = math.radians(float(angle))
                ue.vx = speed * math.sin(theta)
                ue.vy = speed * math.cos(theta)

            ue.sumo_id = sumo_id
            ue.sumo_entity_type = entity_type
            ue.sumo_road_id = data.get("road_id")

        stale_sumo_ids = set(self._sumo_entity_to_ue_id) - seen_sumo_ids
        for sumo_id in stale_sumo_ids:
            ue_id = self._sumo_entity_to_ue_id.pop(sumo_id)
            self._fading_users.pop(ue_id, None)
            if ue_id in self._ues:
                ue = self._ues[ue_id]
                old_gnb = self._get_gnb_by_id(ue.serving_gnb)
                if old_gnb is not None:
                    old_gnb.detach_ue(ue.id)
                ue.connected = False
                ue.serving_gnb = None

    def _ue_id_for_sumo_entity(self, sumo_id: str, entity_type: str, slice_type: str, data: Dict):
        if sumo_id in self._sumo_entity_to_ue_id:
            return self._sumo_entity_to_ue_id[sumo_id]

        mapped_ue_ids = set(self._sumo_entity_to_ue_id.values())
        available = [
            ue.id for ue in self._ues.values()
            if ue.id not in mapped_ue_ids
        ]

        if available:
            ue_id = int(sorted(available)[0])
            ue = self._ues[ue_id]
            ue.slice_type = slice_type
        elif self.sumo_auto_add_ues:
            ue_id = self.add_ue(
                x=float(data["x"]),
                y=float(data["y"]),
                slice_type=slice_type,
            )
            ue = self._ues[ue_id]
        else:
            return None

        ue.sumo_id = sumo_id
        ue.sumo_entity_type = entity_type
        self._sumo_entity_to_ue_id[sumo_id] = ue_id
        return ue_id

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def clear_ues(self, reset_ids: bool = True):
        for ue_id in list(self._ues):
            for gnb in self.gnbs:
                if hasattr(gnb, "detach_ue"):
                    gnb.detach_ue(ue_id)

        self._ues.clear()
        self._handover_target_counter.clear()
        self._last_serving_gnb.clear()
        self._prev_serving_gnb.clear()
        self._sumo_entity_to_ue_id.clear()
        self._fading_users.clear()
        self._current_control_ue_id = None
        self._current_control_ue_ids = []
        self._last_candidates = []
        self._last_candidate_map = {}

        if reset_ids:
            self._next_ue_id = 0

    def add_ue(
        self,
        x: float,
        y: float,
        vx: float = 0.0,
        vy: float = 0.0,
        slice_type: str = "eMBB",
        bit_rate: float = 1_000_000.0,
        buffer_size: float = np.inf,
        **ue_kwargs,
    ) -> int:
        ue_id = self._next_ue_id
        self._next_ue_id += 1

        ue = UE(
            id=ue_id,
            slice_ran_id=0,
            traffic_source=CbrSource(bit_rate=bit_rate, step_length=self.step_dt),
            type=CBR,
            x=float(x),
            y=float(y),
            vx=float(vx),
            vy=float(vy),
            slot_length=self.step_dt,
            slice_type=slice_type,
            buffer_size=buffer_size,
            **ue_kwargs,
        )

        best = self._find_best_gnb_for_ue(ue)
        ue.serving_gnb = best.id if best is not None else None
        ue.connected = ue.serving_gnb is not None

        if best is not None:
            best.attach_ue(ue)

        self._ues[ue_id] = ue
        self._handover_target_counter[ue_id] = {}
        self._last_serving_gnb[ue_id] = ue.serving_gnb
        self._prev_serving_gnb[ue_id] = None

        if self._current_control_ue_id is None:
            self._refresh_control_batch()

        return ue_id

    def get_ue(self, ue_id: int) -> UE:
        return self._ues[ue_id]

    def get_all_ues(self) -> List[UE]:
        return list(self._ues.values())

    def get_ue_radio_metrics(self, ue_id: int) -> Dict[str, float]:
        ue = self._ues[ue_id]
        serving = self._get_gnb_by_id(ue.serving_gnb) if ue.serving_gnb is not None else None

        metrics = self._compute_link_metrics(serving, ue) if serving is not None else {
            "rx_power_dbm": -100.0,
            "noise_dbm": -100.0,
            "interference_dbm": -100.0,
            "snr_db": -100.0,
            "sinr_db": self.disconnect_sinr_db,
            "environment_loss_db": float(self._environment_loss_db(ue)),
        }

        return {
            "ue_id": ue.id,
            "serving_gnb": ue.serving_gnb,
            "connected": bool(ue.connected),
            "x": float(ue.x),
            "y": float(ue.y),
            "vx": float(ue.vx),
            "vy": float(ue.vy),
            "queue": float(ue.queue),
            "throughput": float(ue.th),
            "delay_steps": float(ue.wait_time),
            "new_bits": float(ue.new_bits),
            "served_bits": float(ue.bits),
            "scheduled_bits": float(getattr(ue, "scheduled_bits", ue.bits)),
            "dropped_bits": float(getattr(ue, "dropped_bits_step", 0.0)),
            "total_bits_arrived": float(ue.total_bits_arrived),
            "total_bits_dropped": float(getattr(ue, "total_bits_dropped", ue.dropped_bits)),
            "allocated_prbs": int(ue.prbs),
            "rx_probability": float(getattr(ue, "p", 0.0)),
            "mcs": -1 if (not ue.connected or getattr(ue, "mcs", None) is None) else int(ue.mcs),
            "spectral_efficiency": float(getattr(ue, "spectral_efficiency", 0.0)),
            "scheduled_sinr_db": float(getattr(ue, "e_sinr", metrics["sinr_db"])),
            "scheduler_mode": self._last_scheduler_mode,
            "snr_db": float(metrics["snr_db"]),
            "sinr_db": float(metrics["sinr_db"]),
            "rx_power_dbm": float(metrics["rx_power_dbm"]),
            "noise_dbm": float(metrics["noise_dbm"]),
            "interference_dbm": float(metrics["interference_dbm"]),
            "target_gnb": ue.target_gnb,
            "ho_pending": bool(ue.ho_pending),
            "ho_candidate": ue.ho_candidate,
            "ho_counter": int(ue.ho_counter),
            "environment_loss_db": float(metrics["environment_loss_db"]),
        }

    # ------------------------------------------------------------------
    # Candidate selection and observation
    # ------------------------------------------------------------------
    def get_candidate_gnbs(self, ue: UE, top_k: int = 3) -> List:
        scored: List[Tuple[float, object]] = []
        serving = self._get_gnb_by_id(ue.serving_gnb) if ue.serving_gnb is not None else None

        for gnb in self.gnbs:
            if not self._is_in_coverage(gnb, ue):
                continue

            sinr_db = self._get_sinr_db(gnb, ue)
            if (not np.isfinite(sinr_db)) or (sinr_db <= self.disconnect_sinr_db):
                continue

            scored.append((sinr_db, gnb))

        scored.sort(key=lambda x: x[0], reverse=True)

        selected = []
        seen = set()

        if serving is not None:
            serving_sinr = self._get_sinr_db(serving, ue)
            if self._is_in_coverage(serving, ue) and serving_sinr > self.disconnect_sinr_db:
                selected.append(serving)
                seen.add(serving.id)

        for _, gnb in scored:
            if gnb.id in seen:
                continue
            selected.append(gnb)
            seen.add(gnb.id)
            if len(selected) >= top_k + (1 if serving is not None and serving.id in seen else 0):
                break

        return selected[: top_k + 1]

    def build_ue_observation(self, ue: UE, candidates: List) -> np.ndarray:
        serving = self._get_gnb_by_id(ue.serving_gnb) if ue.serving_gnb is not None else None

        # Remove serving from candidates
        alt_candidates = [g for g in candidates if serving is None or g.id != serving.id]
        alt_candidates = alt_candidates[: self.max_candidates]

        # ---------- UE FEATURES ----------
        obs = [
            float(ue.queue),  # Q_u
            float(ue.th),  # T_u
            float(ue.wait_time),  # D_u
            float(ue.bits),  # B_u
            float(ue.prbs),  # P_u
        ]

        obs.extend(self._encode_ue_slice_type(ue))  # 3 values

        # ---------- SERVING FEATURES ----------
        if serving is not None and self._is_in_coverage(serving, ue):
            m = self._compute_link_metrics(serving, ue)

            gamma_s = m["sinr_db"]
            eta_s = m["snr_db"]
            R_s = m["rx_power_dbm"]
            I_s = m["interference_dbm"]
            L_s = self._estimate_gnb_load(serving.id)
            M_s = self._get_gnb_priority_features(serving, ue)[-1]

        else:
            gamma_s, eta_s = -100.0, -100.0
            R_s, I_s = -100.0, -100.0
            L_s, M_s = 1.0, 1.0

        obs.extend([gamma_s, eta_s, R_s, I_s, L_s, M_s])

        # ---------- CANDIDATES ----------
        for gnb in alt_candidates:
            m = self._compute_link_metrics(gnb, ue)

            gamma_i = m["sinr_db"]
            eta_i = m["snr_db"]
            R_i = m["rx_power_dbm"]
            I_i = m["interference_dbm"]
            L_i = self._estimate_gnb_load(gnb.id)
            M_i = self._get_gnb_priority_features(gnb, ue)[-1]

            # Relative candidate features.
            delta_gamma = gamma_i - gamma_s
            delta_L = L_s - L_i

            obs.extend([
                gamma_i, eta_i, R_i, I_i, L_i, M_i,
                delta_gamma, delta_L
            ])

        # ---------- PADDING ----------
        while len(obs) < self.per_ue_obs_dim:
            obs.extend([
                -100.0, -100.0, -100.0, -100.0, 1.0, 1.0,
                0.0, 0.0  # deltas
            ])

        obs = np.asarray(obs[: self.per_ue_obs_dim], dtype=np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1e6, neginf=-100.0)

    def build_batch_observation(self, ue_ids: List[int]) -> np.ndarray:
        obs_list: List[np.ndarray] = []

        self._last_candidate_map = {}
        for ue_id in ue_ids[: self.control_top_k]:
            if ue_id not in self._ues:
                obs_list.append(np.zeros((self.per_ue_obs_dim,), dtype=np.float32))
                continue

            ue = self._ues[ue_id]
            candidates = self.get_candidate_gnbs(ue, top_k=self.max_candidates)
            self._last_candidate_map[ue_id] = [g.id for g in candidates]
            obs_list.append(self.build_ue_observation(ue, candidates))

        while len(obs_list) < self.control_top_k:
            obs_list.append(np.zeros((self.per_ue_obs_dim,), dtype=np.float32))

        batch_obs = np.concatenate(obs_list, axis=0).astype(np.float32)
        batch_obs = np.nan_to_num(batch_obs, nan=0.0, posinf=1e6, neginf=self.disconnect_sinr_db)
        return batch_obs

    # ------------------------------------------------------------------
    # Legacy direct-wrapper reward
    # ------------------------------------------------------------------
    def compute_reassociation_reward(
        self,
        ue: UE,
        target_gnb,
        handover_done: bool,
        pingpong: bool,
    ) -> float:
        th_norm = self._clip01(ue.th / 1e7)
        q_norm = self._clip01(ue.queue / 1e6)
        delay_norm = self._clip01(ue.wait_time / 100.0)

        ho = 1.0 if handover_done else 0.0
        pp = 1.0 if pingpong else 0.0
        outage = 0.0 if (target_gnb is not None and ue.connected) else 1.0

        if target_gnb is None:
            sinr_norm = 0.0
            load_norm = 1.0
        else:
            metrics = self._compute_link_metrics(target_gnb, ue)
            sinr_norm = self._normalize_sinr_db(metrics["sinr_db"])
            load_norm = self._clip01(self._estimate_gnb_load(target_gnb.id))

        sla_term = self._slice_sla_bonus(ue, th_norm, delay_norm, sinr_norm, load_norm)

        r_ue = (
            self.w_th * th_norm
            - self.w_q * q_norm
            - self.w_d * delay_norm
            - self.w_ho * ho
            - self.w_pp * pp
            + self.w_sla * sla_term
            - self.w_out * outage
        )

        sigma_L = self._compute_network_load_std()
        r_network = -self.w_imb * sigma_L

        reward = self.alpha * r_ue + (1.0 - self.alpha) * r_network

        self._last_reward_breakdown = {
            "alpha": float(self.alpha),
            "th_norm": float(th_norm),
            "q_norm": float(q_norm),
            "delay_norm": float(delay_norm),
            "handover_flag": float(ho),
            "pingpong_flag": float(pp),
            "sla_term": float(sla_term),
            "outage_flag": float(outage),
            "r_ue": float(r_ue),
            "sigma_L": float(sigma_L),
            "r_network": float(r_network),
            "total": float(reward),
        }

        return float(reward)

    # ------------------------------------------------------------------
    # Internal step helpers
    # ------------------------------------------------------------------
    def _advance_gnbs(self) -> List[float]:
        rewards = []
        for gnb in self.gnbs:
            reward = 0.0
            if hasattr(gnb, "n_slices_l1") and hasattr(gnb, "step"):
                n_slices = max(int(gnb.n_slices_l1), 1)
                base = int(gnb.n_prbs // n_slices)
                action = np.full((n_slices,), base, dtype=int)
                rem = int(gnb.n_prbs - action.sum())
                if rem > 0:
                    action[:rem] += 1

                try:
                    _state, info = gnb.step(action.tolist())
                    if isinstance(info, dict):
                        if "reward" in info:
                            reward = float(info.get("reward", 0.0))
                        elif "SLA_labels" in info:
                            reward = float(np.mean(info.get("SLA_labels", [0.0])))
                except Exception:
                    reward = 0.0
            rewards.append(reward)
        return rewards

    def _ensure_mcs_scheduler(self):
        if self._pf_scheduler is not None and self._mcs_codeset is not None:
            return True

        try:
            from channel_models import DATASET_DIR, MCSCodeset
            from schedulers import ProportionalFair
        except Exception:
            self.use_mcs_scheduler = False
            self._last_scheduler_mode = "shannon_fallback"
            return False

        self._mcs_codeset = MCSCodeset()
        urllc_mcs_codeset = MCSCodeset(DATASET_DIR / "mcs_codeset_urllc.csv")
        self._pf_scheduler = ProportionalFair(
            self._mcs_codeset,
            granularity=2,
            slot_length=self.step_dt,
            mcs_codesets_by_slice={"URLLC": urllc_mcs_codeset},
        )
        self._last_scheduler_mode = "mcs_pf_csv_fading_slice_mcs"
        return True

    def _ensure_fading_samples(self, n_prbs: int):
        if self._fading_samples is not None:
            return self._fading_samples

        dataset_dir = Path(__file__).resolve().parent / "datasets"
        filenames = [
            dataset_dir / "fading_trace_EPA_3kmph.csv",
            dataset_dir / "fading_trace_ETU_3kmph.csv",
            dataset_dir / "fading_trace_EVA_60kmph.csv",
        ]

        samples = []
        for filename in filenames:
            matrix = np.genfromtxt(filename, delimiter=",")
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)
            if matrix.shape[0] < n_prbs:
                reps = int(np.ceil(n_prbs / matrix.shape[0]))
                matrix = np.tile(matrix, (reps, 1))
            samples.append(matrix[:n_prbs, :])

        self._fading_samples = samples
        return self._fading_samples

    def _frequency_selective_snr_vector(self, ue: UE, nominal_sinr_db: float, n_prbs: int):
        samples = self._ensure_fading_samples(n_prbs)

        if ue.id not in self._fading_users:
            trace_idx = int(self._rng.integers(len(samples)))
            n_cols = int(samples[trace_idx].shape[1])
            self._fading_users[ue.id] = {
                "trace_idx": trace_idx,
                "index": int(self._rng.integers(n_cols)),
                "step": int(self._rng.choice([-1, 1])),
                "n_cols": n_cols,
            }

        state = self._fading_users[ue.id]
        trace = samples[state["trace_idx"]]

        for _ in range(8):
            state["index"] += state["step"]
            if state["index"] >= state["n_cols"] or state["index"] < 0:
                state["index"] = int(self._rng.integers(state["n_cols"]))
                state["step"] = int(self._rng.choice([-1, 1]))

            fading = trace[:, state["index"]]
            if not np.isnan(np.sum(fading)):
                return np.asarray(fading, dtype=float) + float(nominal_sinr_db)

        return np.full(n_prbs, float(nominal_sinr_db), dtype=float)

    def _estimate_required_prbs(self, ue, sinr_db):
        sinr_linear = max(10.0 ** (sinr_db / 10.0), 1e-6)
        rb_bw = 180e3

        spectral_eff = math.log2(1.0 + sinr_linear)
        spectral_eff = min(max(spectral_eff, 0.0), 8.0)

        bits_per_prb = rb_bw * self.step_dt * spectral_eff

        if bits_per_prb <= 0:
            return 0

        demand_bits = max(float(ue.queue), 0.0)
        return int(np.ceil(demand_bits / bits_per_prb))

    def _mark_ue_radio_disconnected(self, ue: UE):
        ue.connected = False
        ue.prbs = 0
        ue.bits = 0
        ue.scheduled_bits = 0
        ue.p = 0
        ue.mcs = None
        ue.spectral_efficiency = 0.0
        ue.serving_power_dbm = -100.0
        ue.interference_dbm = -100.0
        ue.noise_dbm = -100.0
        ue.estimate_snr([self.disconnect_sinr_db])
        ue.estimate_sinr(self.disconnect_sinr_db)

    def _simulate_radio_and_service(self):
        attached = self._group_ues_by_serving_gnb()

        for gnb_id, ue_list in attached.items():
            if gnb_id is None:
                for ue in ue_list:
                    self._mark_ue_radio_disconnected(ue)
                    ue.transmission_step(received=False)
                continue

            gnb = self._get_gnb_by_id(gnb_id)

            if gnb is None:
                for ue in ue_list:
                    self._mark_ue_radio_disconnected(ue)
                    ue.transmission_step(received=False)
                continue

            metrics_map = {}
            for ue in ue_list:
                metrics_map[ue.id] = self._compute_link_metrics(gnb, ue)

            if self.use_mcs_scheduler and self._ensure_mcs_scheduler():
                schedulable_ues = []
                for ue in ue_list:
                    metrics = metrics_map[ue.id]
                    sinr_db = metrics["sinr_db"]
                    snr_db = metrics["snr_db"]

                    ue.serving_power_dbm = metrics["rx_power_dbm"]
                    ue.noise_dbm = metrics["noise_dbm"]
                    ue.interference_dbm = metrics["interference_dbm"]
                    ue.estimate_sinr(float(sinr_db))

                    if (not np.isfinite(sinr_db)) or (sinr_db <= self.disconnect_sinr_db):
                        self._mark_ue_radio_disconnected(ue)
                        ue.transmission_step(received=False)
                        continue

                    ue.connected = True
                    n_prbs = max(int(gnb.n_prbs), 1)
                    snr_vector = self._frequency_selective_snr_vector(
                        ue=ue,
                        nominal_sinr_db=float(sinr_db),
                        n_prbs=n_prbs,
                    )
                    ue.estimate_snr(snr_vector)
                    ue.estimate_sinr(float(np.mean(snr_vector)))
                    schedulable_ues.append(ue)

                if schedulable_ues and int(gnb.n_prbs) > 0:
                    self._pf_scheduler.allocate(schedulable_ues, int(gnb.n_prbs))

                    for ue in schedulable_ues:
                        received = bool(ue.prbs and self._rng.random() < float(ue.p))
                        ue.transmission_step(received)
                else:
                    for ue in schedulable_ues:
                        ue.prbs = 0
                        ue.bits = 0
                        ue.p = 0
                        ue.transmission_step(received=False)

                continue

            remaining_prbs = int(gnb.n_prbs)

            sorted_ues = sorted(
                ue_list,
                key=lambda u: (
                    u.queue,
                    -(metrics_map[u.id]["sinr_db"] if np.isfinite(metrics_map[u.id]["sinr_db"]) else -1e9)
                ),
                reverse=True
            )

            for ue in sorted_ues:
                metrics = metrics_map[ue.id]

                rx_dbm = metrics["rx_power_dbm"]
                noise_dbm = metrics["noise_dbm"]
                interf_dbm = metrics["interference_dbm"]
                sinr_db = metrics["sinr_db"]
                snr_db = metrics["snr_db"]

                ue.serving_power_dbm = rx_dbm
                ue.noise_dbm = noise_dbm
                ue.interference_dbm = interf_dbm

                ue.estimate_sinr(float(sinr_db))
                ue.estimate_snr([float(snr_db)] if np.isfinite(snr_db) else [self.disconnect_sinr_db])

                if (not np.isfinite(sinr_db)) or (sinr_db <= self.disconnect_sinr_db):
                    self._mark_ue_radio_disconnected(ue)
                    ue.transmission_step(received=False)
                    continue

                ue.connected = True

                required_prbs = self._estimate_required_prbs(ue, sinr_db)
                allocated_prbs = min(required_prbs, remaining_prbs)

                ue.prbs = allocated_prbs
                remaining_prbs -= allocated_prbs

                if allocated_prbs <= 0:
                    ue.bits = 0
                    ue.transmission_step(received=False)
                    continue

                ue.bits = self._estimate_bits_for_ue(
                    ue=ue,
                    sinr_db=sinr_db,
                    prbs=allocated_prbs,
                    gnb=gnb,
                )

                ue.transmission_step(received=True)

    def _interpret_action_for_ue(self, action, ue: UE, candidates: List):
        if np.isscalar(action) or isinstance(action, (int, np.integer)):
            try:
                chosen_idx = int(action)
            except Exception:
                chosen_idx = int(np.asarray(action).item())
        else:
            arr = np.asarray(action, dtype=float).reshape(-1)
            if arr.size == 1:
                chosen_idx = int(arr[0])
            else:
                chosen_idx = int(np.argmax(arr))

        serving = self._get_gnb_by_id(ue.serving_gnb) if ue.serving_gnb is not None else None
        alt_candidates = [g for g in candidates if serving is None or g.id != serving.id]
        alt_candidates = alt_candidates[: self.max_candidates]

        if chosen_idx == 0:
            return serving

        alt_idx = chosen_idx - 1
        if 0 <= alt_idx < len(alt_candidates):
            return alt_candidates[alt_idx]
        return serving

    def _apply_handover_logic(self, ue: UE, target_gnb) -> bool:
        current_id = ue.serving_gnb
        target_id = None if target_gnb is None else target_gnb.id

        if target_id is None:
            ue.target_gnb = None
            ue.ho_pending = False
            ue.ho_candidate = None
            ue.ho_counter = 0
            ue.connected = False
            ue.serving_gnb = None
            return False

        if current_id == target_id:
            ue.target_gnb = current_id
            ue.ho_pending = False
            ue.ho_candidate = None
            ue.ho_counter = 0
            ue.connected = True
            return False

        current_gnb = self._get_gnb_by_id(current_id) if current_id is not None else None

        target_sinr = self._get_sinr_db(target_gnb, ue)
        current_sinr = self._get_sinr_db(current_gnb, ue) if current_gnb is not None else self.disconnect_sinr_db

        if target_sinr <= self.disconnect_sinr_db:
            ue.target_gnb = current_id
            ue.ho_pending = False
            ue.ho_candidate = None
            ue.ho_counter = 0
            return False

        improvement = target_sinr - current_sinr

        if improvement < self.handover_hysteresis:
            ue.target_gnb = current_id
            ue.ho_pending = False
            ue.ho_candidate = None
            ue.ho_counter = 0
            return False

        counter_map = self._handover_target_counter.setdefault(ue.id, {})
        counter_map[target_id] = counter_map.get(target_id, 0) + 1

        ue.target_gnb = target_id
        ue.ho_pending = True
        ue.ho_candidate = target_id
        ue.ho_counter = counter_map[target_id]

        if counter_map[target_id] >= self.handover_ttt:
            self._prev_serving_gnb[ue.id] = self._last_serving_gnb.get(ue.id)
            self._last_serving_gnb[ue.id] = current_id

            old_serving = current_id
            new_serving = target_id

            self.handover_events.append({
                "step": int(self._step_count),
                "ue_id": int(ue.id),
                "from_gnb": -1 if old_serving is None else int(old_serving),
                "to_gnb": int(new_serving),
            })

            ue.serving_gnb = target_id
            ue.connected = True
            ue.ho_pending = False
            ue.ho_candidate = None
            ue.ho_counter = 0
            counter_map.clear()
            return True

        return False

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------
    def get_history(self):
        return list(self.history)

    def get_handover_events(self):
        return list(self.handover_events)

    def _collect_gnb_slice_info(self) -> List[Dict]:
        def to_builtin(value):
            if isinstance(value, dict):
                return {to_builtin(k): to_builtin(v) for k, v in value.items()}
            if isinstance(value, list):
                return [to_builtin(v) for v in value]
            if isinstance(value, tuple):
                return [to_builtin(v) for v in value]
            if isinstance(value, np.ndarray):
                return to_builtin(value.tolist())
            if isinstance(value, np.generic):
                return value.item()
            return value

        slice_info = []

        for gnb in self.gnbs:
            gnb_row = {
                "gnb_id": int(gnb.id),
                "n_prbs": int(getattr(gnb, "n_prbs", 0)),
                "slices": [],
            }

            for idx, l1 in enumerate(getattr(gnb, "slices_l1", [])):
                l1_type = str(getattr(l1, "type", "unknown"))
                l1_row = {
                    "index": int(idx),
                    "type": l1_type,
                    "n_prbs": int(getattr(l1, "n_prbs", 0)),
                    "wrapper_managed": bool(getattr(l1, "wrapper_managed", False)),
                }

                if hasattr(l1, "get_info"):
                    try:
                        l1_row["info"] = to_builtin(l1.get_info())
                    except Exception:
                        l1_row["info"] = {}

                gnb_row["slices"].append(l1_row)

            slice_info.append(gnb_row)

        return slice_info

    def _build_info(self, per_gnb_rewards: Optional[List[float]] = None) -> Dict:
        ue_per_gnb = [0] * self.n_gnbs
        connected = 0
        disconnected = 0

        for ue in self._ues.values():
            if ue.connected and ue.serving_gnb is not None:
                connected += 1
                gidx = self._gnb_index_from_id(ue.serving_gnb)
                if gidx is not None:
                    ue_per_gnb[gidx] += 1
            else:
                disconnected += 1

        if per_gnb_rewards is None:
            per_gnb_rewards = [0.0] * self.n_gnbs

        info = {
            "step_count": self._step_count,
            "n_gnbs": self.n_gnbs,
            "n_tracked_ues": len(self._ues),
            "n_connected_ues": connected,
            "n_disconnected_ues": disconnected,
            "ue_per_gnb": ue_per_gnb,
            "per_gnb_rewards": list(per_gnb_rewards),
            "mean_gnb_reward": float(np.mean(per_gnb_rewards)) if per_gnb_rewards else 0.0,
            "current_control_ue_id": self._current_control_ue_id,
            "current_control_ue_ids": list(self._current_control_ue_ids),
            "reward_mode": self.reward_mode,
            "radio_dt": self.step_dt,
            "mobility_dt": self.mobility_dt,
            "radio_substeps": self.radio_substeps,
            "gnb_slice_info": self._collect_gnb_slice_info(),
        }

        if self.use_sumo_mobility:
            info["use_sumo_mobility"] = True
            info["n_sumo_entities"] = len(self._sumo_entity_to_ue_id)
            info["sumo_entity_to_ue_id"] = dict(self._sumo_entity_to_ue_id)

        if self._last_reward_breakdown:
            info["reward_breakdown"] = dict(self._last_reward_breakdown)

        return info

    # ------------------------------------------------------------------
    # Internal utilities
    # ------------------------------------------------------------------
    def _get_observation_for_current_batch(self) -> np.ndarray:
        if not self._current_control_ue_ids:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        obs = self.build_batch_observation(self._current_control_ue_ids)
        if self._current_control_ue_ids:
            first_id = self._current_control_ue_ids[0]
            self._last_candidates = self._last_candidate_map.get(first_id, [])
        else:
            self._last_candidates = []
        return obs

    def _find_best_gnb_for_ue(self, ue: UE):
        best_gnb = None
        best_sinr = -np.inf
        for gnb in self.gnbs:
            sinr_db = self._get_sinr_db(gnb, ue)
            if sinr_db > best_sinr:
                best_sinr = sinr_db
                best_gnb = gnb
        return best_gnb

    def _group_ues_by_serving_gnb(self) -> Dict[Optional[int], List[UE]]:
        groups: Dict[Optional[int], List[UE]] = {}
        for ue in self._ues.values():
            groups.setdefault(ue.serving_gnb, []).append(ue)
        return groups

    def _gnb_index_from_id(self, gnb_id: Optional[int]) -> Optional[int]:
        if gnb_id is None:
            return None
        for idx, gnb in enumerate(self.gnbs):
            if gnb.id == gnb_id:
                return idx
        return None

    def _get_gnb_by_id(self, gnb_id: Optional[int]):
        if gnb_id is None:
            return None
        for gnb in self.gnbs:
            if gnb.id == gnb_id:
                return gnb
        return None

    def _is_in_coverage(self, gnb, ue: UE) -> bool:
        if hasattr(gnb, "is_point_in_coverage"):
            return bool(gnb.is_point_in_coverage(ue.x, ue.y))
        return True

    def _get_rx_power_dbm(self, gnb, ue: UE) -> float:
        if gnb is None:
            return -100.0
        if hasattr(gnb, "get_received_power_dbm"):
            try:
                value = float(gnb.get_received_power_dbm(ue.x, ue.y))
                return value if np.isfinite(value) else -100.0
            except Exception:
                return -100.0
        return -100.0

    def _get_noise_power_dbm(self, gnb) -> float:
        if gnb is None:
            return -100.0
        if hasattr(gnb, "get_noise_power_dbm"):
            try:
                value = float(gnb.get_noise_power_dbm())
                return value if np.isfinite(value) else -100.0
            except Exception:
                pass
        return -100.0

    def _dbm_to_watts(self, p_dbm: float) -> float:
        if not np.isfinite(p_dbm):
            return 0.0
        return 10.0 ** ((p_dbm - 30.0) / 10.0)

    def _watts_to_dbm(self, p_watts: float) -> float:
        if p_watts <= 0.0:
            return -100.0
        return 10.0 * np.log10(p_watts) + 30.0

    def _compute_interference_watts(self, serving_gnb, ue: UE) -> float:
        if serving_gnb is None:
            return 0.0

        total_watts = 0.0
        for other in self.gnbs:
            if other.id == serving_gnb.id:
                continue

            try:
                same_carrier = serving_gnb.uses_same_carrier(other)
            except Exception:
                same_carrier = False

            if not same_carrier:
                continue

            if not self._is_in_coverage(other, ue):
                continue

            if hasattr(other, "get_received_power_watts"):
                p_w = float(other.get_received_power_watts(ue.x, ue.y))
            else:
                p_dbm = self._get_rx_power_dbm(other, ue)
                p_w = self._dbm_to_watts(p_dbm)

            total_watts += max(p_w, 0.0)

        return total_watts

    def _compute_link_metrics(self, gnb, ue: UE) -> Dict[str, float]:
        env_loss_db = self._environment_loss_db(ue)

        if gnb is None or not self._is_in_coverage(gnb, ue):
            noise_dbm = self._get_noise_power_dbm(gnb) if gnb is not None else -100.0
            return {
                "rx_power_dbm": -100.0,
                "noise_dbm": float(noise_dbm),
                "interference_dbm": -100.0,
                "snr_db": -100.0,
                "sinr_db": self.disconnect_sinr_db,
                "environment_loss_db": float(env_loss_db),
            }

        rx_dbm = self._get_rx_power_dbm(gnb, ue) - env_loss_db
        noise_dbm = self._get_noise_power_dbm(gnb)

        if not np.isfinite(rx_dbm) or not np.isfinite(noise_dbm):
            return {
                "rx_power_dbm": float(rx_dbm) if np.isfinite(rx_dbm) else -100.0,
                "noise_dbm": float(noise_dbm) if np.isfinite(noise_dbm) else -100.0,
                "interference_dbm": -100.0,
                "snr_db": -100.0,
                "sinr_db": self.disconnect_sinr_db,
                "environment_loss_db": float(env_loss_db),
            }

        sig_w = self._dbm_to_watts(rx_dbm)
        noise_w = self._dbm_to_watts(noise_dbm)
        interf_w = self._compute_interference_watts(gnb, ue)

        snr_db = rx_dbm - noise_dbm
        sinr_lin = sig_w / max(noise_w + interf_w, 1e-15)
        sinr_db = 10.0 * np.log10(max(sinr_lin, 1e-15))

        sinr_db = float(np.clip(sinr_db, -20.0, 40.0))
        snr_db = float(np.clip(snr_db, -20.0, 40.0))

        return {
            "rx_power_dbm": float(rx_dbm),
            "noise_dbm": float(noise_dbm),
            "interference_dbm": float(self._watts_to_dbm(interf_w)),
            "snr_db": float(snr_db),
            "sinr_db": float(sinr_db),
            "environment_loss_db": float(env_loss_db),
        }

    def _get_sinr_db(self, gnb, ue: UE) -> float:
        return float(self._compute_link_metrics(gnb, ue)["sinr_db"])

    def _get_snr_db(self, gnb, ue: UE) -> float:
        if gnb is None:
            return -100.0

        for method_name in ("get_ue_snr", "get_snr_db", "get_snr"):
            if hasattr(gnb, method_name):
                method = getattr(gnb, method_name)
                try:
                    value = float(method(ue.x, ue.y))
                    return value if np.isfinite(value) else -100.0
                except TypeError:
                    try:
                        value = float(method(ue))
                        return value if np.isfinite(value) else -100.0
                    except Exception:
                        pass
                except Exception:
                    pass

        rx = self._get_rx_power_dbm(gnb, ue)
        noise = self._get_noise_power_dbm(gnb)
        return float(rx - noise)

    def _estimate_gnb_load(self, gnb_id: int) -> float:
        gnb = self._get_gnb_by_id(gnb_id)
        if gnb is None:
            return 1.0

        for method_name in ("get_load", "load"):
            if hasattr(gnb, method_name):
                attr = getattr(gnb, method_name)
                try:
                    value = float(attr() if callable(attr) else attr)
                    if np.isfinite(value):
                        return self._clip01(value)
                except Exception:
                    pass

        # PRB allocation always sums to total_prbs (PF fair-share), so
        # used_prbs / total_prbs = 1.0 regardless of UE count — useless as a
        # load signal.  Use UE count relative to a capacity reference instead.
        total_prbs = max(int(getattr(gnb, "n_prbs", 1)), 1)
        n_attached = sum(
            1 for ue in self._ues.values()
            if ue.serving_gnb == gnb_id and getattr(ue, "connected", True)
        )
        # Reference: 15 PRBs per UE → saturated at n_prbs/15 UEs
        ref = max(total_prbs / 15.0, 1.0)
        return self._clip01(n_attached / ref)

    def _estimate_bits_for_ue(self, ue: UE, sinr_db: float, prbs: int, gnb) -> int:
        sinr_linear = max(10.0 ** (sinr_db / 10.0), 1e-6)
        rb_bw = 180e3
        spectral_eff = math.log2(1.0 + sinr_linear)
        spectral_eff = min(max(spectral_eff, 0.0), 8.0)

        ue.spectral_efficiency = float(spectral_eff)

        bits = prbs * rb_bw * self.step_dt * spectral_eff
        return max(int(bits), 0)

    def _normalize_sinr_db(self, sinr_db: float) -> float:
        if (not np.isfinite(sinr_db)) or (sinr_db <= self.disconnect_sinr_db):
            return 0.0
        return self._clip01((sinr_db + 10.0) / 40.0)

    def _slice_sla_bonus(
        self,
        ue: UE,
        th_norm: float,
        delay_norm: float,
        snr_norm: float,
        load_norm: float,
    ) -> float:
        slice_type = (ue.slice_type or "eMBB").upper()

        if slice_type == "EMBB":
            return self._clip01(0.7 * th_norm + 0.3 * (1.0 - load_norm))
        if slice_type == "URLLC":
            return self._clip01(0.6 * (1.0 - delay_norm) + 0.4 * snr_norm)
        if slice_type == "MMTC":
            return self._clip01(1.0 - load_norm)

        return self._clip01(0.5 * th_norm + 0.5 * (1.0 - load_norm))

    def _is_ping_pong(self, ue: UE) -> bool:
        last_serv = self._last_serving_gnb.get(ue.id)
        prev_serv = self._prev_serving_gnb.get(ue.id)
        if last_serv is None or prev_serv is None:
            return False
        return ue.serving_gnb == prev_serv and ue.serving_gnb != last_serv

    @staticmethod
    def _clip01(x: float) -> float:
        return float(np.clip(x, 0.0, 1.0))

    @staticmethod
    def _snr_fill_value() -> float:
        return -20.0

    def _get_speed(self, ue):
        return float(np.sqrt(ue.vx ** 2 + ue.vy ** 2))

    def _get_distance(self, gnb, ue):
        if gnb is None:
            return 1e6
        if hasattr(gnb, "distance_to_ue"):
            return float(gnb.distance_to_ue(ue.x, ue.y))
        return float(np.sqrt((gnb.x - ue.x) ** 2 + (gnb.y - ue.y) ** 2))

    def _get_approach_score(self, gnb, ue, eps=1e-9):
        if gnb is None:
            return 0.0

        dx = float(gnb.x - ue.x)
        dy = float(gnb.y - ue.y)
        vx = float(ue.vx)
        vy = float(ue.vy)

        v_norm = np.sqrt(vx * vx + vy * vy)
        d_norm = np.sqrt(dx * dx + dy * dy)

        if v_norm < eps or d_norm < eps:
            return 0.0

        score = (vx * dx + vy * dy) / (v_norm * d_norm + eps)
        return float(np.clip(score, -1.0, 1.0))
