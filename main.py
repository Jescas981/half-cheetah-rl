import argparse
import math
from pathlib import Path

import torch

from evaluation import evaluate
from models import FULL_OBSERVATION_SIZE, VELOCITY_OBSERVATION_SIZE
from rl.dqn import DEFAULT_ACTION_BINS, DuelingDQN
from rl.ppo import PPO
from train.common import ObservationStats
from train.dqn import train_dqn
from train.ppo import train_ppo


def run_checkpoint_path(path):
    if path.resolve().parent.parent.name == "tensorboard":
        return path
    return path.parent / "tensorboard" / path.stem / path.name


def main():
    parser = argparse.ArgumentParser(description="Train, evaluate, or visualize a HalfCheetah agent.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Train or resume from a checkpoint.")
    mode.add_argument("--eval", action="store_true", help="Evaluate a checkpoint without a window.")
    parser.add_argument("--seed", type=int,
                        help="Training seed, or first evaluation seed (100 for --eval, 42 for visualization).")
    parser.add_argument("--playback-speed", type=float,
                        help="Visualization speed relative to simulated time (0.5 is half speed).")
    parser.add_argument("--eval-episodes", type=int, default=25, help="Number of episodes in --eval mode.")
    parser.add_argument("--algorithm", choices=("ppo", "dueling-dqn"),
                        help="Algorithm for a new run (default: ppo). Saved checkpoints identify their algorithm.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint file or run name.")
    parser.add_argument("--velocity-only", action="store_true",
                        help="Start a new model using only the nine velocity components.")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--rollouts", type=int, help="Additional training rollouts (default: 10000).")
    budget.add_argument("--total-rollouts", type=int, help="Train until this cumulative rollout count.")
    parser.add_argument("--n_rollout", "--n-rollout", type=int, default=100,
                        help="Maximum steps per environment per rollout.")
    parser.add_argument("--rollout-across-episodes", action="store_true",
                        help="Fill each Dueling DQN rollout even when an episode ends.")
    parser.add_argument("--envs", type=int, default=1, help="Number of training environments.")
    parser.add_argument("--env-workers", type=int, default=4,
                        help="Maximum simulation threads (1 steps environments sequentially).")
    parser.add_argument("--log-every", type=int, default=50,
                        help="Print a training summary every N rollouts (0 prints only the final summary).")
    args = parser.parse_args()

    if args.rollouts is None:
        args.rollouts = 10_000
    if args.total_rollouts is not None and (not args.train or args.total_rollouts < 1):
        parser.error("--total-rollouts requires --train and a positive count")
    if args.train and min(args.rollouts, args.n_rollout, args.envs, args.env_workers) < 1:
        parser.error("--rollouts, --n-rollout, --envs and --env-workers must be positive")
    if args.log_every < 0:
        parser.error("--log-every must be nonnegative")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.playback_speed is not None and (
        not math.isfinite(args.playback_speed) or args.playback_speed <= 0
    ):
        parser.error("--playback-speed must be finite and positive")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be positive")
    if args.checkpoint is None:
        name = "dueling_dqn_checkpoint.pt" if args.algorithm == "dueling-dqn" else "ppo_checkpoint.pt"
        args.checkpoint = Path(__file__).with_name(name)
    destination = run_checkpoint_path(args.checkpoint)
    source = destination if destination.is_file() else args.checkpoint
    if not args.train and not source.is_file():
        parser.error(f"checkpoint not found at {destination} or {args.checkpoint}. Run with --train first.")

    checkpoint = None
    algorithm = args.algorithm or "ppo"
    observation_size = VELOCITY_OBSERVATION_SIZE if args.velocity_only else FULL_OBSERVATION_SIZE
    if source.is_file():
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        algorithm = checkpoint.get("algorithm", "ppo")
        if args.algorithm is not None and args.algorithm != algorithm:
            parser.error(f"checkpoint uses {algorithm}, select a different checkpoint for {args.algorithm}")
        observation_size = checkpoint.get("observation_size", FULL_OBSERVATION_SIZE)
        if args.velocity_only and observation_size != VELOCITY_OBSERVATION_SIZE:
            parser.error("--velocity-only requires a new checkpoint path or an existing velocity-only checkpoint")
    if args.train and algorithm == "dueling-dqn" and args.envs != 1:
        parser.error("Dueling DQN uses one environment; set --envs 1")
    if args.rollout_across_episodes and (not args.train or algorithm != "dueling-dqn"):
        parser.error("--rollout-across-episodes requires Dueling DQN training")
    if args.train:
        if checkpoint is not None:
            saved_seed = checkpoint.get("train_seed")
            if args.seed is not None and args.seed != saved_seed:
                parser.error("training seed differs from the checkpoint; use a new checkpoint path")
            args.seed = saved_seed
            if saved_seed is not None and (
                checkpoint["envs"] != args.envs or checkpoint["n_rollout"] != args.n_rollout
            ):
                parser.error("resume with the checkpoint's --envs and --n-rollout")
            if checkpoint.get("rollout_across_episodes", False) != args.rollout_across_episodes:
                parser.error("resume with the checkpoint's --rollout-across-episodes setting")
        if args.total_rollouts is not None:
            completed = checkpoint.get("rollout", 0) if checkpoint is not None else 0
            args.rollouts = args.total_rollouts - completed
            if args.rollouts <= 0:
                print(f"Already complete: {destination} ({completed} rollouts)", flush=True)
                return
        if args.seed is not None:
            torch.manual_seed(args.seed)
    if algorithm == "dueling-dqn":
        action_bins = checkpoint.get("action_bins", 3) if checkpoint is not None else DEFAULT_ACTION_BINS
        agent = DuelingDQN(observation_size=observation_size, action_bins=action_bins)
        network = agent.network
        state_key = "network"
        trainer = train_dqn
        action_fn = agent.action_for_eval
    else:
        agent = PPO(observation_size=observation_size)
        network = agent.actor
        state_key = "actor"
        trainer = train_ppo
        action_fn = None
    if checkpoint is not None:
        network.load_state_dict(checkpoint[state_key])

    if args.train:
        args.checkpoint = destination
        torch.set_num_threads(1)
        trainer(agent, args, checkpoint)
    else:
        stats = checkpoint.get("observation_stats")
        stats = ObservationStats(stats) if stats is not None else None
        seed = args.seed if args.seed is not None else (100 if args.eval else 42)
        count = args.eval_episodes if args.eval else 1
        evaluate(
            network, stats, range(seed, seed + count),
            render=not args.eval, playback_speed=args.playback_speed,
            observation_size=observation_size, action_fn=action_fn,
        )


if __name__ == "__main__":
    main()
