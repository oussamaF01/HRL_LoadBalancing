#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the HRL v3 manager on SUMO city scenarios.

Typical flow:
    1. Train or load the worker:
       python train_worker.py --curriculum sumo
    2. Train the manager:
       python train_manager.py --worker-model models_hrl/worker_curriculum_final.zip

For a quick pipeline check:
       python train_manager.py --quick
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from manager_agent import HRLManagerEnv, LyapunovLearningRateCallback, ManagerConfig
from senario_multi_gnodeb import scenarios
from train_worker import (
    DEFAULT_MAX_EPISODE_STEPS,
    DEFAULT_MOBILITY_DT,
    DEFAULT_RADIO_DT,
    DEFAULT_RADIO_SUBSTEPS,
    DEFAULT_SEED,
    DEFAULT_SLOTS_PER_STEP,
    TIMING_PRESETS,
    make_env,
)


PPO_MANAGER_KWARGS = {
    "policy": "MlpPolicy",
    "learning_rate": 1e-4,
    "n_steps": 128,
    "batch_size": 64,
    "n_epochs": 8,
    "gamma": 0.95,
    "gae_lambda": 0.90,
    "clip_range": 0.1,
    "ent_coef": 0.01,
    "vf_coef": 0.8,
    "target_kl": 0.02,
    "max_grad_norm": 0.5,
    "policy_kwargs": {"net_arch": [256, 256]},
    "seed": DEFAULT_SEED,
    "verbose": 1,
    "device": "cpu",
}


class MultiScenarioManagerEnv(gym.Env):
    """
    Chooses a SUMO city scenario at reset and delegates to HRLManagerEnv.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario_names,
        worker_model=None,
        seed=DEFAULT_SEED,
        timing="fast",
        max_manager_ues=64,
        max_group_size=5,
        worker_horizon=3,
        cache_scenarios=False,
        scenario_switch_episodes=25,
    ):
        super().__init__()
        if not scenario_names:
            raise ValueError("scenario_names must not be empty")

        self.scenario_names = list(scenario_names)
        self.rng = np.random.default_rng(seed)
        self.seed_value = int(seed)
        self.worker_model = worker_model
        self.timing = TIMING_PRESETS[timing]
        self.cache_scenarios = bool(cache_scenarios)
        self.scenario_switch_episodes = max(1, int(scenario_switch_episodes))
        self.episode_idx = 0
        self.base_envs = {}

        self.config = ManagerConfig(
            max_manager_ues=int(max_manager_ues),
            max_group_size=int(max_group_size),
            worker_horizon=int(worker_horizon),
            stochastic_selection=True,
        )
        first = self.scenario_names[0]
        self.base_envs[first] = self._make_base_env(first)
        self.manager_env = HRLManagerEnv(
            self.base_envs[first],
            worker_model=self.worker_model,
            config=self.config,
            seed=self.seed_value,
        )
        self.current_scenario_name = first
        self.observation_space = self.manager_env.observation_space
        self.action_space = self.manager_env.action_space

    def _make_base_env(self, scenario_name):
        scenario_seed = self.seed_value + self.scenario_names.index(scenario_name)
        return make_env(
            scenario_name=scenario_name,
            seed=scenario_seed,
            slots_per_step=DEFAULT_SLOTS_PER_STEP,
            max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
            step_dt=float(self.timing["radio_dt"]),
            mobility_dt=float(self.timing["mobility_dt"]),
            radio_substeps=int(self.timing["radio_substeps"]),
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

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.episode_idx == 0:
            scenario_name = self.current_scenario_name
        elif self.episode_idx % self.scenario_switch_episodes == 0:
            scenario_name = str(self.rng.choice(self.scenario_names))
        else:
            scenario_name = self.current_scenario_name

        self.episode_idx += 1
        self.current_scenario_name = scenario_name
        base_env = self._get_base_env(scenario_name)
        self.manager_env.base_env = base_env
        self.manager_env.worker_env.base_env = base_env
        obs, info = self.manager_env.reset(seed=seed, options=options)
        info["scenario_name"] = scenario_name
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.manager_env.step(action)
        info["scenario_name"] = self.current_scenario_name
        return obs, reward, terminated, truncated, info

    def close(self):
        for env in self.base_envs.values():
            env.close()
        super().close()


class ManagerCSVLogger(BaseCallback):
    def __init__(self, log_path: Path, check_freq=500, verbose=1):
        super().__init__(verbose=verbose)
        self.log_path = Path(log_path)
        self.check_freq = int(check_freq)
        self.rows = []

    def _on_training_start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "manager_reward" not in info:
                continue
            self.rows.append({
                "step": int(self.num_timesteps),
                "scenario": info.get("scenario_name"),
                "reward": float(info.get("manager_reward", 0.0)),
                "utility": float(info.get("global_utility", 0.0)),
                "mode": info.get("selected_mode"),
                "group_size": int(info.get("group_size", 0)),
                "handover_delta": int(info.get("handover_delta", 0)),
                "selected_ue_ids": " ".join(str(x) for x in info.get("selected_ue_ids", [])),
            })

        if self.num_timesteps % self.check_freq == 0:
            self._flush()
            if self.verbose and self.rows:
                recent = self.rows[-min(100, len(self.rows)):]
                mean_reward = np.mean([r["reward"] for r in recent])
                print(f"[manager step {self.num_timesteps}] mean_recent_reward={mean_reward:.4f}")
        return True

    def _on_training_end(self) -> None:
        self._flush()

    def _flush(self):
        if not self.rows:
            return
        fieldnames = list(self.rows[0].keys())
        with self.log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the HRL v3 manager on SUMO city scenarios.")
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Scenario names from senario_multi_gnodeb.py. Defaults to all active SUMO city scenarios.",
    )
    parser.add_argument(
        "--worker-model",
        default="models_hrl/worker_curriculum_final.zip",
        help="Path to a pretrained worker .zip. If missing, a heuristic worker fallback is used.",
    )
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--quick", action="store_true", help="Run a 1000-step smoke training pass.")
    parser.add_argument("--timing", choices=sorted(TIMING_PRESETS), default="fast")
    parser.add_argument("--max-manager-ues", type=int, default=64)
    parser.add_argument("--max-group-size", type=int, default=5)
    parser.add_argument("--worker-horizon", type=int, default=3)
    parser.add_argument(
        "--scenario-switch-episodes",
        type=int,
        default=25,
        help="Keep the same SUMO city for this many manager episodes before sampling another city.",
    )
    parser.add_argument(
        "--cache-scenarios",
        action="store_true",
        help="Keep SUMO city envs alive after first use. Faster resets, but starts/keeps more SUMO processes.",
    )
    return parser.parse_args()


def load_worker_model(path: str):
    model_path = Path(path)
    if not model_path.exists():
        print(f"[manager] worker model not found at {model_path}; using heuristic worker fallback.")
        return None

    print(f"[manager] loading worker model from {model_path}")
    return PPO.load(model_path, device="cpu")


def main():
    args = parse_args()
    scenario_names = args.scenarios or list(scenarios)
    for name in scenario_names:
        if name not in scenarios:
            raise KeyError(f"Unknown scenario '{name}'. Valid scenarios: {sorted(scenarios)}")

    total_timesteps = 1_000 if args.quick else int(args.total_timesteps)
    worker_model = load_worker_model(args.worker_model)

    env = Monitor(
        MultiScenarioManagerEnv(
            scenario_names=scenario_names,
            worker_model=worker_model,
            seed=DEFAULT_SEED,
            timing=args.timing,
            max_manager_ues=args.max_manager_ues,
            max_group_size=args.max_group_size,
            worker_horizon=args.worker_horizon,
            cache_scenarios=args.cache_scenarios,
            scenario_switch_episodes=args.scenario_switch_episodes,
        )
    )

    save_dir = Path("models_hrl")
    log_dir = Path("logs_hrl") / "manager_sumo_city"
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print("Observation space:", env.observation_space)
    print("Action space:", env.action_space)
    print("Scenarios:", scenario_names)
    print("Timesteps:", total_timesteps)

    model = PPO(env=env, **PPO_MANAGER_KWARGS)
    callbacks = [
        ManagerCSVLogger(log_dir / "manager_training_log.csv", check_freq=500),
        LyapunovLearningRateCallback(delta=0.05, patience=10, factor=0.9, verbose=1),
    ]

    model.learn(total_timesteps=total_timesteps, callback=callbacks)

    out_path = save_dir / "manager_sumo_city_final"
    model.save(out_path)
    print(f"Manager model saved -> {out_path}")

    obs, info = env.reset(seed=999)
    rewards = []
    for step in range(20):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        print(
            f"eval step={step:02d} "
            f"scenario={info.get('scenario_name')} "
            f"reward={float(reward):.4f} "
            f"mode={info.get('selected_mode')} "
            f"group={info.get('selected_ue_ids')}"
        )
        if terminated or truncated:
            obs, info = env.reset(seed=999 + step)

    print(f"Eval mean reward: {np.mean(rewards):.4f}")
    env.close()


if __name__ == "__main__":
    main()
