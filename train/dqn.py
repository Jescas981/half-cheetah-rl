from collections import deque
from time import perf_counter

import gymnasium as gym
import torch

from .common import (
    CHECKPOINT_INTERVAL,
    MAX_EPISODE_STEPS,
    ObservationStats,
    environment_seed,
    observation_tensor,
    save_checkpoint,
    training_logger,
)


def train_dqn(agent, args, checkpoint):
    generator = torch.Generator().manual_seed(42 if args.seed is None else args.seed)
    stats = ObservationStats(observation_size=agent.observation_size)
    returns = deque(maxlen=50)
    completed = episodes = steps = 0
    if checkpoint is not None:
        agent.target.load_state_dict(checkpoint["target"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        if "replay" in checkpoint:
            agent.replay.load_state_dict(checkpoint["replay"])
        else:
            print("Replay buffer starts empty when resuming from a snapshot.")
        generator.set_state(checkpoint["generator"])
        stats = ObservationStats(checkpoint["observation_stats"])
        completed, episodes, steps = (checkpoint[key] for key in ("rollout", "episodes", "steps"))
        returns.extend(checkpoint["recent_returns"])
        print(f"Resuming Dueling DQN | Completed rollouts: {completed} | Episodes: {episodes}")

    logger = training_logger(args.checkpoint, completed)
    writer = logger.experiment
    last_rollout = completed + args.rollouts
    env = None
    observation = None
    try:
        env = gym.make("HalfCheetah-v5", max_episode_steps=MAX_EPISODE_STEPS)
        for rollout_idx in range(completed + 1, last_rollout + 1):
            start = perf_counter()
            states = []
            rollout_return = velocity_sum = 0.0
            for _ in range(args.n_rollout):
                if observation is None:
                    reset_index = steps if args.rollout_across_episodes else rollout_idx - 1
                    raw, _ = env.reset(seed=environment_seed(args.seed, reset_index))
                    observation = observation_tensor(raw, agent.observation_size)
                action = agent.select_action(stats.normalize(observation), generator, steps)
                raw, reward, terminated, truncated, info = env.step(agent.actions[action].numpy())
                next_observation = observation_tensor(raw, agent.observation_size)
                agent.replay.add(observation, action, reward, next_observation, terminated)
                states.append(observation)
                rollout_return += float(reward)
                velocity_sum += float(info["x_velocity"])
                steps += 1
                agent.update(generator, steps, stats.normalize)
                if terminated or truncated:
                    episodes += 1
                    observation = None
                    if not args.rollout_across_episodes:
                        break
                else:
                    observation = next_observation

            stats.update(torch.stack(states))
            returns.append(rollout_return)
            avg_return = sum(returns) / len(returns)
            count = len(states)
            speed = velocity_sum / count
            distance = velocity_sum * env.unwrapped.dt
            elapsed = perf_counter() - start
            logger.log_metrics({
                "train/return": rollout_return,
                "train/avg_return": avg_return,
                "train/episodes": episodes,
                "train/transitions": count,
                "train/x_speed_mps": speed,
                "train/x_distance_m": distance,
                "train/epsilon": agent.epsilon(steps),
                "train/importance_beta": agent.importance_beta(steps),
                "time/total_seconds": elapsed,
                "time/steps_per_second": count / elapsed,
            }, step=rollout_idx)

            if rollout_idx % CHECKPOINT_INTERVAL == 0 or rollout_idx == last_rollout:
                state = {
                    "algorithm": "dueling-dqn",
                    "action_bins": agent.action_bins,
                    "network": agent.network.state_dict(),
                    "target": agent.target.state_dict(),
                    "optimizer": agent.optimizer.state_dict(),
                    "observation_size": agent.observation_size,
                    "observation_stats": stats.state_dict(),
                    "generator": generator.get_state(),
                    "rollout": rollout_idx,
                    "episodes": episodes,
                    "steps": steps,
                    "envs": args.envs,
                    "n_rollout": args.n_rollout,
                    "train_seed": args.seed,
                    "rollout_across_episodes": args.rollout_across_episodes,
                    "recent_returns": list(returns),
                }
                snapshot = args.checkpoint.with_name(
                    f"n_episode__{episodes:06d}__rollout__{rollout_idx:06d}__{args.checkpoint.name}"
                )
                save_checkpoint(snapshot, state)
                save_checkpoint(args.checkpoint, {**state, "replay": agent.replay.state_dict()})
                writer.flush()

            if rollout_idx == last_rollout or (args.log_every and rollout_idx % args.log_every == 0):
                print(
                    f"Rollout {rollout_idx:5d} | Episodes {episodes} | Steps {count:4d} | "
                    f"Return {rollout_return:8.2f} | Avg {avg_return:8.2f} | "
                    f"X speed {speed:+.2f} m/s | X distance {distance:+.2f} m | "
                    f"Epsilon {agent.epsilon(steps):.3f} | {count / elapsed:.0f} steps/s",
                    flush=True,
                )
    finally:
        writer.close()
        if env is not None:
            env.close()
