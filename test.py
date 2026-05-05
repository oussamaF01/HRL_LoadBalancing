#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Worker evaluation suite.

Runs the trained worker deterministically across every scenario and every
WorkerMode, then produces:
  - per-mode success rates
  - per-scenario success rates
  - reason code distribution
  - reward statistics
  - a simple pass/fail verdict

Usage:
    python eval_worker.py --model models_hrl/worker_curriculum_final
    python eval_worker.py --model models_hrl/worker_stage_1_simple  --episodes 200
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from scenario_creator import create_env
from senario_multi_gnodeb import scenarios
from worker_agent import WorkerMode, WorkerReassociationEnv, MODE_NAMES


# ─────────────────────────────────────────────────────────────────────
#  Env helpers  (same as training)
# ─────────────────────────────────────────────────────────────────────

def scenario_to_gnb_configs(sc):
    return [
        {"id": i, "x": x, "y": y,
         "coverage_radius": r, "carrier_id": c, "n_prbs": p}
        for i, ((x, y), r, c, p) in enumerate(
            zip(sc["gnb_positions"], sc["coverage_radius"],
                sc["carrier_ids"],   sc["max_prbs_per_gnb"]))
    ]


def make_base_env(scenario_name, seed=0, slots_per_step=10,
                  max_episode_steps=100):
    rng = np.random.default_rng(seed)
    sc  = scenarios[scenario_name]

    env = create_env(
        rng=rng, n=1, multi_gnb=True,
        gnb_configs=scenario_to_gnb_configs(sc),
        slots_per_step=slots_per_step,
        coverage_radius=250,
        handover_hysteresis=0.0, handover_ttt=1,
        outage_penalty=1.0, handover_penalty=0.1,
        use_mean_gnb_reward=True, verbose=False,
        max_episode_steps=max_episode_steps,
        alpha=0.8, w_th=2.0, w_q=1.0, w_d=0.5,
        w_ho=0.5, w_pp=1.0, w_sla=1.5,
        w_out=3.0, w_imb=1.0,
    )
    env.reset(seed=seed)

    n_ues     = int(sc.get("n_ues", 50))
    positions = np.array(sc["gnb_positions"], dtype=float)
    radii     = np.array(sc["coverage_radius"], dtype=float)

    slice_types = []
    for s in sc.get("slices", [{"type": "eMBB", "count": 1}]):
        slice_types += [s["type"]] * int(s["count"])
    if not slice_types:
        slice_types = ["eMBB"]

    rng2 = np.random.default_rng(seed + 1)
    for i in range(n_ues):
        g      = int(rng2.integers(0, len(positions)))
        cx, cy = positions[g]
        r      = float(radii[g]) * 0.8
        angle  = rng2.uniform(0, 2 * np.pi)
        dist   = r * np.sqrt(rng2.uniform(0, 1))
        env.add_ue(
            x=cx + dist * np.cos(angle),
            y=cy + dist * np.sin(angle),
            vx=rng2.uniform(-2.0, 2.0),
            vy=rng2.uniform(-2.0, 2.0),
            slice_type=slice_types[i % len(slice_types)],
            bit_rate=1_000_000.0,
        )
    return env


# ─────────────────────────────────────────────────────────────────────
#  Single-episode rollout
# ─────────────────────────────────────────────────────────────────────

def run_episode(model, worker_env, seed):
    """
    Run one deterministic episode.
    Returns a dict with reward, steps, primary_code, modifier_code.
    """
    obs, info = worker_env.reset(seed=seed)
    total_reward = 0.0
    steps        = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = worker_env.step(action)
        total_reward += float(reward)
        steps        += 1
        if terminated or truncated:
            break

    return {
        "reward":        total_reward,
        "steps":         steps,
        "primary_code":  info.get("primary_code", "UNKNOWN"),
        "modifier_code": info.get("modifier_code"),
        "mode":          info.get("mode", "unknown"),
        "ue_id":         info.get("ue_id"),
        "handover_done": info.get("handover_done", False),
    }


# ─────────────────────────────────────────────────────────────────────
#  Evaluation per (scenario, mode)
# ─────────────────────────────────────────────────────────────────────

def evaluate(model, scenario_names, n_episodes_per_cell=20,
             horizon=10, seed_base=1000):
    """
    For each scenario × mode combination, run n_episodes_per_cell episodes.

    Returns a nested dict:
        results[scenario_name][mode_name] = list of episode dicts
    """
    results = defaultdict(lambda: defaultdict(list))

    for sc_name in scenario_names:
        print(f"\n  Scenario: {sc_name}")
        base_env = make_base_env(sc_name, seed=seed_base)

        for mode in WorkerMode:
            worker_env = WorkerReassociationEnv(
                base_env=base_env,
                horizon=horizon,
            )
            worker_env.set_task(
                ue_id=_pick_ue(base_env, mode),
                mode=mode,
            )

            for ep in range(n_episodes_per_cell):
                ep_seed = seed_base + int(mode) * 1000 + ep
                result  = run_episode(model, worker_env,
                                      seed=ep_seed)
                result["scenario"] = sc_name
                results[sc_name][MODE_NAMES[mode]].append(result)

            sr = _success_rate(results[sc_name][MODE_NAMES[mode]])
            print(f"    {MODE_NAMES[mode]:<25} success={sr:.0%}  "
                  f"({int(sr*n_episodes_per_cell)}/{n_episodes_per_cell})")

    return results


def _pick_ue(base_env, mode):
    """Pick first UE that has at least one candidate gNB."""
    all_ues = base_env.get_all_ues()
    for ue in all_ues:
        cands = base_env.get_candidate_gnbs(
            ue, top_k=base_env.max_candidates)
        if cands:
            return ue.id
    return all_ues[0].id


def _success_rate(episode_list):
    if not episode_list:
        return 0.0
    return sum(1 for e in episode_list
               if e["primary_code"] == "SUCCESS") / len(episode_list)


# ─────────────────────────────────────────────────────────────────────
#  Aggregate statistics
# ─────────────────────────────────────────────────────────────────────

def aggregate(results):
    """
    Compute:
      - per_mode:     {mode_name: success_rate}
      - per_scenario: {scenario_name: success_rate}
      - reason_codes: Counter of all primary codes
      - rewards:      list of all episode rewards
    """
    per_mode     = defaultdict(list)
    per_scenario = defaultdict(list)
    reason_codes = Counter()
    rewards      = []

    for sc_name, modes in results.items():
        for mode_name, episodes in modes.items():
            for ep in episodes:
                success = int(ep["primary_code"] == "SUCCESS")
                per_mode[mode_name].append(success)
                per_scenario[sc_name].append(success)
                reason_codes[ep["primary_code"]] += 1
                rewards.append(ep["reward"])

    per_mode_sr     = {m: np.mean(v) for m, v in per_mode.items()}
    per_scenario_sr = {s: np.mean(v) for s, v in per_scenario.items()}

    return {
        "per_mode":     per_mode_sr,
        "per_scenario": per_scenario_sr,
        "reason_codes": reason_codes,
        "rewards":      rewards,
        "overall_sr":   np.mean(list(per_scenario_sr.values())),
    }


# ─────────────────────────────────────────────────────────────────────
#  Plots
# ─────────────────────────────────────────────────────────────────────

def save_plots(agg, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-mode bar chart
    fig, ax = plt.subplots(figsize=(10, 4))
    modes  = list(agg["per_mode"].keys())
    rates  = [agg["per_mode"][m] for m in modes]
    colors = ["green" if r >= 0.5 else "orange" if r >= 0.3
              else "red" for r in rates]
    bars = ax.bar(modes, rates, color=colors, alpha=0.8)
    ax.axhline(0.5, color="black", linestyle="--",
               linewidth=0.8, label="target 50%")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success rate")
    ax.set_title("Worker success rate per mode")
    ax.legend()
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{r:.0%}", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "eval_per_mode.png", dpi=150)
    plt.close(fig)

    # 2. Per-scenario bar chart
    fig, ax = plt.subplots(figsize=(10, 4))
    scenarios_list = list(agg["per_scenario"].keys())
    rates          = [agg["per_scenario"][s] for s in scenarios_list]
    colors = ["green" if r >= 0.5 else "orange" if r >= 0.3
              else "red" for r in rates]
    bars = ax.bar(scenarios_list, rates, color=colors, alpha=0.8)
    ax.axhline(0.5, color="black", linestyle="--",
               linewidth=0.8, label="target 50%")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Success rate")
    ax.set_title("Worker success rate per scenario")
    ax.legend()
    for bar, r in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{r:.0%}", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "eval_per_scenario.png", dpi=150)
    plt.close(fig)

    # 3. Reason code distribution
    fig, ax = plt.subplots(figsize=(10, 4))
    codes  = list(agg["reason_codes"].keys())
    counts = [agg["reason_codes"][c] for c in codes]
    color_map = {
        "SUCCESS":              "green",
        "ENV_NO_CANDIDATE":     "steelblue",
        "ENV_ALL_OVERLOADED":   "steelblue",
        "ENV_MODE_UNREACHABLE": "steelblue",
        "POLICY_TIMEOUT":       "orange",
        "POLICY_OSCILLATION":   "red",
        "UNKNOWN":              "gray",
    }
    colors = [color_map.get(c, "gray") for c in codes]
    ax.bar(codes, counts, color=colors, alpha=0.8)
    ax.set_ylabel("Count")
    ax.set_title("Reason code distribution\n"
                 "(blue=env fault, orange/red=policy fault)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(out_dir / "eval_reason_codes.png", dpi=150)
    plt.close(fig)

    # 4. Reward distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(agg["rewards"], bins=40, color="steelblue", alpha=0.8,
            edgecolor="white")
    ax.axvline(np.mean(agg["rewards"]), color="red", linestyle="--",
               label=f"mean={np.mean(agg['rewards']):.3f}")
    ax.axvline(0, color="black", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Episode reward")
    ax.set_ylabel("Count")
    ax.set_title("Worker episode reward distribution")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "eval_reward_dist.png", dpi=150)
    plt.close(fig)

    print(f"\nPlots saved to {out_dir}/")


# ─────────────────────────────────────────────────────────────────────
#  Pass / Fail verdict
# ─────────────────────────────────────────────────────────────────────

PASS_CRITERIA = {
    # overall success rate must be at least this
    "overall_sr_min": 0.40,
    # no single mode should be below this
    "per_mode_min":   0.20,
    # POLICY_* codes should be < this fraction of all episodes
    "policy_fault_max": 0.60,
    # mean reward should be positive
    "mean_reward_min": 0.0,
}


def verdict(agg):
    print("\n" + "═" * 55)
    print("  WORKER EVALUATION VERDICT")
    print("═" * 55)

    checks = []

    # 1. Overall success rate
    osr = agg["overall_sr"]
    ok  = osr >= PASS_CRITERIA["overall_sr_min"]
    checks.append(ok)
    status = "✓ PASS" if ok else "✗ FAIL"
    print(f"  {status}  Overall success rate: "
          f"{osr:.1%}  (min {PASS_CRITERIA['overall_sr_min']:.0%})")

    # 2. Per-mode minimum
    worst_mode = min(agg["per_mode"], key=agg["per_mode"].get)
    worst_sr   = agg["per_mode"][worst_mode]
    ok = worst_sr >= PASS_CRITERIA["per_mode_min"]
    checks.append(ok)
    status = "✓ PASS" if ok else "✗ FAIL"
    print(f"  {status}  Worst mode ({worst_mode}): "
          f"{worst_sr:.1%}  (min {PASS_CRITERIA['per_mode_min']:.0%})")

    # 3. Policy fault rate
    total   = sum(agg["reason_codes"].values())
    p_faults = (agg["reason_codes"].get("POLICY_TIMEOUT", 0) +
                agg["reason_codes"].get("POLICY_OSCILLATION", 0))
    pfr  = p_faults / max(total, 1)
    ok   = pfr <= PASS_CRITERIA["policy_fault_max"]
    checks.append(ok)
    status = "✓ PASS" if ok else "✗ FAIL"
    print(f"  {status}  Policy fault rate: "
          f"{pfr:.1%}  (max {PASS_CRITERIA['policy_fault_max']:.0%})")

    # 4. Mean reward
    mr = np.mean(agg["rewards"])
    ok = mr >= PASS_CRITERIA["mean_reward_min"]
    checks.append(ok)
    status = "✓ PASS" if ok else "✗ FAIL"
    print(f"  {status}  Mean reward: "
          f"{mr:.4f}  (min {PASS_CRITERIA['mean_reward_min']})")

    print("─" * 55)
    all_pass = all(checks)
    if all_pass:
        print("  ✓ WORKER READY — safe to proceed to manager training")
    else:
        n_fail = sum(1 for c in checks if not c)
        print(f"  ✗ WORKER NOT READY — {n_fail} check(s) failed")
        print("    → Train more steps or tune reward weights before")
        print("      adding the manager.")
    print("═" * 55)

    return all_pass


# ─────────────────────────────────────────────────────────────────────
#  Full report printout
# ─────────────────────────────────────────────────────────────────────

def print_report(agg):
    print("\n── Per-mode success rates ──────────────────────────")
    for mode, sr in sorted(agg["per_mode"].items(),
                           key=lambda x: -x[1]):
        bar = "█" * int(sr * 20) + "░" * (20 - int(sr * 20))
        print(f"  {mode:<25} {bar}  {sr:.1%}")

    print("\n── Per-scenario success rates ──────────────────────")
    for sc, sr in sorted(agg["per_scenario"].items(),
                         key=lambda x: -x[1]):
        bar = "█" * int(sr * 20) + "░" * (20 - int(sr * 20))
        print(f"  {sc:<35} {bar}  {sr:.1%}")

    print("\n── Reason code breakdown ───────────────────────────")
    total = sum(agg["reason_codes"].values())
    for code, count in agg["reason_codes"].most_common():
        pct = count / total
        bar = "█" * int(pct * 20) + "░" * (20 - int(pct * 20))
        print(f"  {code:<30} {bar}  {pct:.1%}  ({count})")

    print(f"\n── Reward stats ────────────────────────────────────")
    r = agg["rewards"]
    print(f"  mean={np.mean(r):.4f}  std={np.std(r):.4f}  "
          f"min={np.min(r):.4f}  max={np.max(r):.4f}")


# ─────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────

ALL_EVAL_SCENARIOS = [
    "scenario_3gnb_overlap",
    "scenario_3gnb_overlap_large",
    "scenario_4gnb_mixed",
    "scenario_7gnb_hex_overlap",
    "scenario_9gnb_dense_overlap",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="models_hrl/worker_curriculum_final",
        help="Path to saved PPO model (without .zip)",
    )
    parser.add_argument(
        "--episodes", type=int, default=50,
        help="Episodes per (scenario × mode) cell",
    )
    parser.add_argument(
        "--horizon", type=int, default=10,
        help="Worker horizon (steps per episode)",
    )
    parser.add_argument(
        "--scenarios", nargs="+", default=ALL_EVAL_SCENARIOS,
        help="Scenario names to evaluate on",
    )
    parser.add_argument(
        "--out", default="eval_results",
        help="Output directory for plots and logs",
    )
    args = parser.parse_args()

    # ── Load model ────────────────────────────────────────────────────
    model_path = Path(args.model)
    print(f"Loading model from {model_path} ...")
    model = PPO.load(model_path, device="cpu")
    print("Model loaded.")

    # Validate scenarios
    for sc in args.scenarios:
        if sc not in scenarios:
            raise KeyError(f"Unknown scenario: '{sc}'")

    print(f"\nEvaluating {len(args.scenarios)} scenarios × "
          f"{len(WorkerMode)} modes × {args.episodes} episodes each")
    print(f"Total episodes: "
          f"{len(args.scenarios) * len(WorkerMode) * args.episodes}\n")

    # ── Run evaluation ────────────────────────────────────────────────
    results = evaluate(
        model=model,
        scenario_names=args.scenarios,
        n_episodes_per_cell=args.episodes,
        horizon=args.horizon,
    )

    # ── Aggregate and report ──────────────────────────────────────────
    agg = aggregate(results)
    print_report(agg)
    save_plots(agg, Path(args.out))
    ready = verdict(agg)

    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())