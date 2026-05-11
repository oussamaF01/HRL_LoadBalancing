#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Alternating joint training for HRL v3 on SUMO city scenarios.

This file implements the practical joint phase:
    1. Warm up or load the worker.
    2. Repeat:
       - update the worker for a short chunk on worker tasks,
       - update the manager for a slower chunk using the latest worker frozen
         underneath it.

Stable-Baselines trains one PPO policy at a time, so this is alternating joint
training rather than one monolithic two-policy optimizer.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn

from manager_agent import LyapunovLearningRateCallback
from senario_multi_gnodeb import scenarios
from train_manager import (
    ManagerCSVLogger,
    MultiScenarioManagerEnv,
    PPO_MANAGER_KWARGS,
)
from train_worker import (
    DEFAULT_BAD_POOL_SIZE,
    DEFAULT_MAX_EPISODE_STEPS,
    DEFAULT_MOBILITY_DT,
    DEFAULT_RADIO_DT,
    DEFAULT_RADIO_SUBSTEPS,
    DEFAULT_SEED,
    DEFAULT_SLOTS_PER_STEP,
    DEFAULT_WARMUP_STEPS,
    MultiScenarioWorkerEnv,
    PPO_KWARGS,
    StageLogger,
    TIMING_PRESETS,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Joint HRL v3 training on SUMO city scenarios.")
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Scenario names from senario_multi_gnodeb.py. Defaults to all active SUMO city scenarios.",
    )
    parser.add_argument("--timing", choices=sorted(TIMING_PRESETS), default="fast")
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--worker-warmup-steps", type=int, default=20_000)
    parser.add_argument("--worker-steps-per-cycle", type=int, default=10_000)
    parser.add_argument("--manager-steps-per-cycle", type=int, default=5_000)
    parser.add_argument("--worker-horizon", type=int, default=10)
    parser.add_argument("--manager-worker-horizon", type=int, default=3)
    parser.add_argument("--max-manager-ues", type=int, default=64)
    parser.add_argument("--max-group-size", type=int, default=5)
    parser.add_argument("--scenario-switch-episodes", type=int, default=25)
    parser.add_argument("--cache-scenarios", action="store_true")
    parser.add_argument("--worker-model", default=None, help="Optional worker checkpoint to resume from.")
    parser.add_argument("--manager-model", default=None, help="Optional manager checkpoint to resume from.")
    parser.add_argument("--quick", action="store_true", help="Small smoke run.")
    return parser.parse_args()


def build_worker_env(
    scenario_names,
    timing,
    seed,
    horizon,
    scenario_switch_episodes,
    cache_scenarios,
):
    return Monitor(
        MultiScenarioWorkerEnv(
            scenario_names=scenario_names,
            horizon=horizon,
            seed=seed,
            slots_per_step=DEFAULT_SLOTS_PER_STEP,
            max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
            step_dt=float(timing["radio_dt"]),
            mobility_dt=float(timing["mobility_dt"]),
            radio_substeps=int(timing["radio_substeps"]),
            bad_pool_size=DEFAULT_BAD_POOL_SIZE,
            warmup_steps=DEFAULT_WARMUP_STEPS,
            cache_scenarios=cache_scenarios,
            scenario_switch_episodes=scenario_switch_episodes,
            sumo_bootstrap_steps=60,
        )
    )


def build_manager_env(
    scenario_names,
    timing_name,
    worker_model,
    seed,
    max_manager_ues,
    max_group_size,
    worker_horizon,
    scenario_switch_episodes,
    cache_scenarios,
):
    return Monitor(
        MultiScenarioManagerEnv(
            scenario_names=scenario_names,
            worker_model=worker_model,
            seed=seed,
            timing=timing_name,
            max_manager_ues=max_manager_ues,
            max_group_size=max_group_size,
            worker_horizon=worker_horizon,
            cache_scenarios=cache_scenarios,
            scenario_switch_episodes=scenario_switch_episodes,
        )
    )


def load_or_create_ppo(path, env, kwargs, name):
    if path:
        ckpt = Path(path)
        if ckpt.exists():
            print(f"[joint] loading {name} from {ckpt}")
            model = PPO.load(ckpt, env=env, device="cpu")
            return model
        print(f"[joint] {name} checkpoint not found at {ckpt}; creating a new model.")

    return PPO(env=env, **kwargs)


def set_model_lr(model, lr):
    model.learning_rate = float(lr)
    model.lr_schedule = get_schedule_fn(float(lr))


def main():
    args = parse_args()
    scenario_names = args.scenarios or list(scenarios)
    for name in scenario_names:
        if name not in scenarios:
            raise KeyError(f"Unknown scenario '{name}'. Valid scenarios: {sorted(scenarios)}")

    if args.quick:
        args.cycles = 1
        args.worker_warmup_steps = 1_000
        args.worker_steps_per_cycle = 1_000
        args.manager_steps_per_cycle = 1_000
        args.scenario_switch_episodes = 5

    timing = TIMING_PRESETS[args.timing]
    save_dir = Path("models_hrl")
    log_dir = Path("logs_hrl") / "joint_sumo_city"
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print("[joint] scenarios:", scenario_names)
    print("[joint] timing:", args.timing, timing)
    print(
        "[joint] schedule: "
        f"warmup={args.worker_warmup_steps}, "
        f"cycles={args.cycles}, "
        f"worker/cycle={args.worker_steps_per_cycle}, "
        f"manager/cycle={args.manager_steps_per_cycle}"
    )

    worker_env = build_worker_env(
        scenario_names=scenario_names,
        timing=timing,
        seed=DEFAULT_SEED,
        horizon=args.worker_horizon,
        scenario_switch_episodes=args.scenario_switch_episodes,
        cache_scenarios=args.cache_scenarios,
    )
    worker_model = load_or_create_ppo(
        args.worker_model,
        worker_env,
        PPO_KWARGS,
        "worker",
    )

    if args.worker_warmup_steps > 0 and args.worker_model is None:
        print(f"[joint] worker warm-up for {args.worker_warmup_steps} steps")
        worker_model.learn(
            total_timesteps=args.worker_warmup_steps,
            callback=StageLogger(
                stage_name="joint_worker_warmup",
                log_dir=log_dir / "worker_warmup",
                check_freq=1_000,
            ),
            reset_num_timesteps=False,
        )
        worker_model.save(save_dir / "joint_worker_warmup")

    manager_env = build_manager_env(
        scenario_names=scenario_names,
        timing_name=args.timing,
        worker_model=worker_model,
        seed=DEFAULT_SEED + 5_000,
        max_manager_ues=args.max_manager_ues,
        max_group_size=args.max_group_size,
        worker_horizon=args.manager_worker_horizon,
        scenario_switch_episodes=args.scenario_switch_episodes,
        cache_scenarios=args.cache_scenarios,
    )
    manager_model = load_or_create_ppo(
        args.manager_model,
        manager_env,
        PPO_MANAGER_KWARGS,
        "manager",
    )

    for cycle in range(1, args.cycles + 1):
        print(f"\n[joint] ===== cycle {cycle}/{args.cycles}: worker update =====")
        worker_model.set_env(worker_env)
        set_model_lr(worker_model, float(PPO_KWARGS["learning_rate"]) * (0.9 ** (cycle - 1)))
        worker_model.learn(
            total_timesteps=args.worker_steps_per_cycle,
            callback=StageLogger(
                stage_name=f"joint_cycle_{cycle}_worker",
                log_dir=log_dir / f"cycle_{cycle}" / "worker",
                check_freq=1_000,
            ),
            reset_num_timesteps=False,
        )
        worker_ckpt = save_dir / f"joint_worker_cycle_{cycle}"
        worker_model.save(worker_ckpt)

        print(f"\n[joint] ===== cycle {cycle}/{args.cycles}: manager update =====")
        # The manager env references the same worker_model object, now updated.
        manager_model.set_env(manager_env)
        set_model_lr(
            manager_model,
            float(PPO_MANAGER_KWARGS["learning_rate"]) * (0.9 ** (cycle - 1)),
        )
        manager_model.learn(
            total_timesteps=args.manager_steps_per_cycle,
            callback=[
                ManagerCSVLogger(
                    log_dir / f"cycle_{cycle}" / "manager_training_log.csv",
                    check_freq=500,
                ),
                LyapunovLearningRateCallback(delta=0.05, patience=10, factor=0.9),
            ],
            reset_num_timesteps=False,
        )
        manager_ckpt = save_dir / f"joint_manager_cycle_{cycle}"
        manager_model.save(manager_ckpt)
        print(f"[joint] saved {worker_ckpt} and {manager_ckpt}")

    final_worker = save_dir / "joint_worker_final"
    final_manager = save_dir / "joint_manager_final"
    worker_model.save(final_worker)
    manager_model.save(final_manager)
    print(f"\n[joint] final worker saved -> {final_worker}")
    print(f"[joint] final manager saved -> {final_manager}")

    worker_env.close()
    manager_env.close()


if __name__ == "__main__":
    main()
