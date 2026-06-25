#!/usr/bin/env python3
"""
HRL Worker Training Script — PPO via Stable-Baselines3
=======================================================

Time-span reference
-------------------
  1 sim step      = 1 radio slot  = 1 ms
  EWMA warmup     ≈ 50 steps      = 50 ms   (throughput EWMA window)
  URLLC delay SLA = 5 steps       = 5 ms
  Episode         = 200 steps     = 200 ms radio / 200 s mobility
  500 k steps     ≈ 2 500 episodes

  The heuristic re-selects a UE group every sim step.
  The PPO worker makes ONE reassociation decision per sim step.

Usage
-----
  python train_worker.py [options]

  # recommended start
  python train_worker.py --scenario full_stress --total_steps 500000

  # curriculum (stage-based, all 4 scenarios)
  python train_worker.py --scenario curriculum --total_steps 1000000

  # continue from checkpoint
  python train_worker.py --resume logs/worker_full_stress_20250101_120000/checkpoint_200000_steps
"""

import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).parent))
from training_scenarios import SCENARIOS
from worker_training_env import WorkerTrainingEnv


# ── Valid scenario choices ────────────────────────────────────────────────────
VALID_SCENARIOS = list(SCENARIOS.keys()) + ["all", "curriculum"]
# "mini" scenario already included via SCENARIOS dict


# ─────────────────────────────────────────────────────────────────────────────
# CSV logging callback
# ─────────────────────────────────────────────────────────────────────────────

class TrainingLogger(BaseCallback):
    """
    Logs per-step and per-episode metrics to CSV files in `log_dir`.

    Files written
    -------------
    step_log.csv
        One row per training step with raw step metrics.
        Columns: wall_time, total_steps, episode, sim_step, mode,
                 reward, n_handovers, n_connected, n_ues, overload_penalty

    episode_log.csv
        One row per completed episode (truncated).
        Columns: wall_time, total_steps, episode, ep_reward,
                 ep_length, ep_mean_reward, n_handovers,
                 mode_THROUGHPUT_REPAIR, mode_LATENCY_PROTECT,
                 mode_CONNECTIVITY_RESTORE, mode_LOAD_OFFLOAD
    """

    STEP_COLS = [
        "wall_time", "total_steps", "episode", "sim_step",
        "mode", "reward", "n_handovers", "n_connected", "n_ues",
        "overload_penalty",
    ]
    EP_COLS = [
        "wall_time", "total_steps", "episode", "ep_reward",
        "ep_length", "ep_mean_reward", "n_handovers",
        "mode_THROUGHPUT_REPAIR", "mode_LATENCY_PROTECT",
        "mode_CONNECTIVITY_RESTORE", "mode_LOAD_OFFLOAD",
    ]

    def __init__(self, log_dir: Path, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.log_dir = Path(log_dir)

        self._step_path = self.log_dir / "step_log.csv"
        self._ep_path   = self.log_dir / "episode_log.csv"
        self._step_f    = None
        self._ep_f      = None
        self._step_w    = None
        self._ep_w      = None

        # episode accumulators
        self._ep_rewards:    list  = []
        self._ep_ho_count:   int   = 0
        self._ep_mode_count: dict  = {
            "THROUGHPUT_REPAIR": 0, "LATENCY_PROTECT": 0,
            "CONNECTIVITY_RESTORE": 0, "LOAD_OFFLOAD": 0,
        }
        self._t0 = time.time()

    def _on_training_start(self) -> None:
        self._step_f = open(self._step_path, "w", newline="")
        self._ep_f   = open(self._ep_path,   "w", newline="")
        self._step_w = csv.DictWriter(self._step_f, fieldnames=self.STEP_COLS)
        self._ep_w   = csv.DictWriter(self._ep_f,   fieldnames=self.EP_COLS)
        self._step_w.writeheader()
        self._ep_w.writeheader()
        self._step_f.flush()
        self._ep_f.flush()

    def _on_step(self) -> bool:
        info   = self.locals["infos"][0]
        reward = float(self.locals["rewards"][0])
        done   = bool(self.locals["dones"][0])
        wall   = round(time.time() - self._t0, 3)

        # step log
        self._step_w.writerow({
            "wall_time"       : wall,
            "total_steps"     : self.num_timesteps,
            "episode"         : info.get("ep_idx",           0),
            "sim_step"        : info.get("sim_step",         0),
            "mode"            : info.get("mode",             ""),
            "reward"          : round(reward, 6),
            "n_handovers"     : info.get("n_handovers",      0),
            "n_connected"     : info.get("n_connected",      0),
            "n_ues"           : info.get("n_ues",            0),
            "overload_penalty": round(info.get("overload_penalty", 0.0), 6),
        })
        self._step_f.flush()

        # accumulate for episode log
        self._ep_rewards.append(reward)
        self._ep_ho_count += int(info.get("n_handovers", 0))
        mode = info.get("mode", "")
        if mode in self._ep_mode_count:
            self._ep_mode_count[mode] += 1

        if done:
            ep_reward = float(np.sum(self._ep_rewards))
            ep_len    = len(self._ep_rewards)
            self._ep_w.writerow({
                "wall_time"               : wall,
                "total_steps"             : self.num_timesteps,
                "episode"                 : info.get("ep_idx",  0),
                "ep_reward"               : round(ep_reward, 6),
                "ep_length"               : ep_len,
                "ep_mean_reward"          : round(ep_reward / max(ep_len, 1), 6),
                "n_handovers"             : self._ep_ho_count,
                "mode_THROUGHPUT_REPAIR"  : self._ep_mode_count["THROUGHPUT_REPAIR"],
                "mode_LATENCY_PROTECT"    : self._ep_mode_count["LATENCY_PROTECT"],
                "mode_CONNECTIVITY_RESTORE": self._ep_mode_count["CONNECTIVITY_RESTORE"],
                "mode_LOAD_OFFLOAD"       : self._ep_mode_count["LOAD_OFFLOAD"],
            })
            self._ep_f.flush()

            if self.verbose >= 1:
                print(
                    f"  [ep {info.get('ep_idx', 0):>5}]  "
                    f"steps={self.num_timesteps:>8}  "
                    f"reward={ep_reward:+.3f}  "
                    f"HO={self._ep_ho_count:>3}  "
                    f"mode={mode}"
                )

            # reset accumulators
            self._ep_rewards    = []
            self._ep_ho_count   = 0
            self._ep_mode_count = {k: 0 for k in self._ep_mode_count}

        return True

    def _on_training_end(self) -> None:
        for f in (self._step_f, self._ep_f):
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Train the HRL worker with PPO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # scenario
    p.add_argument(
        "--scenario", default="full_stress",
        choices=VALID_SCENARIOS,
        help="Training scenario. 'curriculum' = stage-based progression, "
             "'all' = random mix every episode.",
    )

    # training budget
    p.add_argument("--total_steps",   type=int,   default=500_000,
                   help="Total PPO training timesteps.")
    p.add_argument("--episode_steps", type=int,   default=200,
                   help="Simulation steps per episode (1 step = 1 radio slot = 1 ms).")

    # PPO hyperparameters
    p.add_argument("--lr",          type=float, default=3e-4,
                   help="PPO learning rate.")
    p.add_argument("--n_steps",     type=int,   default=2048,
                   help="PPO rollout buffer size (steps before each update).")
    p.add_argument("--batch_size",  type=int,   default=256,
                   help="PPO mini-batch size.")
    p.add_argument("--n_epochs",    type=int,   default=10,
                   help="PPO gradient epochs per update.")
    p.add_argument("--gamma",       type=float, default=0.99,
                   help="Discount factor.")
    p.add_argument("--gae_lambda",  type=float, default=0.95,
                   help="GAE lambda.")
    p.add_argument("--clip_range",  type=float, default=0.2,
                   help="PPO clipping range.")
    p.add_argument("--ent_coef",    type=float, default=0.01,
                   help="Entropy coefficient (exploration).")
    p.add_argument("--net_arch",    type=int,   nargs="+", default=[256, 256],
                   help="Hidden layer sizes for both policy and value networks.")

    # environment
    p.add_argument("--city",         default="muncgin_city")
    p.add_argument("--profile",      default="midday")
    p.add_argument("--group_size",   type=int,   default=5)
    p.add_argument("--max_cands",    type=int,   default=3)
    p.add_argument("--w_ho",         type=float, default=0.1,
                   help="Handover penalty weight.")
    p.add_argument("--w_overload",   type=float, default=0.5,
                   help="Overload penalty weight.")

    # reproducibility
    p.add_argument("--seed", type=int, default=42)

    # checkpointing
    p.add_argument("--ckpt_freq",  type=int, default=50_000,
                   help="Save a checkpoint every N training steps.")
    p.add_argument("--resume",     type=str, default=None,
                   help="Path to a checkpoint zip to resume training from.")

    # misc
    p.add_argument("--verbose", type=int, default=1,
                   help="0=silent, 1=episode summary, 2=SB3 verbose.")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── log directory with timestamp ──────────────────────────────────────
    ts      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path("logs") / f"worker_{args.scenario}_{ts}"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(f"  HRL Worker Training")
    print(f"  Scenario     : {args.scenario}")
    print(f"  Total steps  : {args.total_steps:,}")
    print(f"  Episode steps: {args.episode_steps}  (= {args.episode_steps} ms radio time)")
    print(f"  Log dir      : {log_dir}")
    print("=" * 65)

    # ── time-span summary ─────────────────────────────────────────────────
    n_eps = args.total_steps // args.episode_steps
    print(f"\n  Timing model:")
    print(f"    1 sim step   = 1 radio slot = 1 ms")
    print(f"    EWMA warmup  ≈ 50 steps     = 50 ms  (first 50 steps noisy)")
    print(f"    URLLC SLA    = 5 ms         = 5 steps")
    print(f"    Episode      = {args.episode_steps} steps = {args.episode_steps} ms radio")
    print(f"    ≈ {n_eps:,} episodes over {args.total_steps:,} steps\n")

    # ── save config ───────────────────────────────────────────────────────
    cfg = vars(args)
    cfg["log_dir"]   = str(log_dir)
    cfg["timestamp"] = ts
    with open(log_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    # ── build training environment ────────────────────────────────────────
    raw_env = WorkerTrainingEnv(
        city          = args.city,
        profile       = args.profile,
        sc_key        = args.scenario,
        episode_steps = args.episode_steps,
        seed          = args.seed,
        group_size    = args.group_size,
        max_cands     = args.max_cands,
        w_ho          = args.w_ho,
        w_overload    = args.w_overload,
    )
    env = Monitor(raw_env, filename=str(log_dir / "monitor"))

    # ── PPO model ─────────────────────────────────────────────────────────
    policy_kwargs = dict(net_arch=args.net_arch)

    # TensorBoard is optional — only enable if installed
    try:
        import tensorboard  # noqa: F401
        tb_log = str(log_dir / "tb")
        print("  TensorBoard logging: enabled")
    except ImportError:
        tb_log = None
        print("  TensorBoard logging: disabled (pip install tensorboard to enable)")

    # MlpPolicy runs faster on CPU; GPU overhead outweighs benefit for small nets
    device = "cpu"

    if args.resume:
        print(f"  Resuming from: {args.resume}")
        model = PPO.load(
            args.resume,
            env=env,
            device=device,
        )
        model.learning_rate = args.lr
    else:
        model = PPO(
            policy          = "MlpPolicy",
            env             = env,
            learning_rate   = args.lr,
            n_steps         = args.n_steps,
            batch_size      = args.batch_size,
            n_epochs        = args.n_epochs,
            gamma           = args.gamma,
            gae_lambda      = args.gae_lambda,
            clip_range      = args.clip_range,
            ent_coef        = args.ent_coef,
            vf_coef         = 0.5,
            max_grad_norm   = 0.5,
            policy_kwargs   = policy_kwargs,
            seed            = args.seed,
            verbose         = max(0, args.verbose - 1),
            device          = device,
            tensorboard_log = tb_log,
        )

    # ── callbacks ─────────────────────────────────────────────────────────
    csv_logger = TrainingLogger(log_dir=log_dir, verbose=args.verbose)

    checkpoint_cb = CheckpointCallback(
        save_freq   = args.ckpt_freq,
        save_path   = str(log_dir),
        name_prefix = "checkpoint",
        verbose     = 0,
    )

    # ── train ─────────────────────────────────────────────────────────────
    t_start = time.time()
    print("  Starting training …\n")

    model.learn(
        total_timesteps = args.total_steps,
        callback        = [csv_logger, checkpoint_cb],
        reset_num_timesteps = (args.resume is None),
        progress_bar    = True,
    )

    elapsed = time.time() - t_start
    print(f"\n  Training complete in {elapsed/60:.1f} min")

    # ── save final model ──────────────────────────────────────────────────
    final_path = log_dir / "worker_final"
    model.save(str(final_path))
    print(f"  Model saved : {final_path}.zip")
    print(f"  Logs        : {log_dir}/step_log.csv")
    print(f"               {log_dir}/episode_log.csv")

    env.close()


if __name__ == "__main__":
    main()
