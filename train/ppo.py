from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import gymnasium as gym
import numpy as np
import torch

from utils.rollout import RolloutBatch

from .common import (
    CHECKPOINT_INTERVAL,
    MAX_EPISODE_STEPS,
    ObservationStats,
    environment_seed,
    observation_tensor,
    save_checkpoint,
    training_logger,
)


def step_environments(env_actions):
    return [env.step(action) for env, action in env_actions]


def train_ppo(ppo_model, args, checkpoint):
    generator = torch.Generator().manual_seed(42 if args.seed is None else args.seed)
    recent_returns = deque(maxlen=50)
    completed = 0
    completed_episodes = 0
    observation_size = ppo_model.observation_size
    stats = ObservationStats(observation_size=observation_size) if checkpoint is None else None

    if checkpoint is not None:
        ppo_model.critic.load_state_dict(checkpoint["critic"])
        ppo_model.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        ppo_model.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        generator.set_state(checkpoint["generator"])
        completed = checkpoint.get("rollout", 0)
        completed_episodes = checkpoint.get("episodes", 0)
        if checkpoint.get("training_mode", "rollout") == "rollout" and checkpoint.get("envs", 1) == args.envs:
            recent_returns.extend(checkpoint["recent_returns"])
        if checkpoint.get("observation_stats") is not None:
            stats = ObservationStats(checkpoint["observation_stats"])
        print(f"Resuming | Completed rollouts: {completed} | Episodes: {completed_episodes}")

    last_rollout = completed + args.rollouts
    logger = training_logger(args.checkpoint, completed)
    writer = logger.experiment

    observations = [None] * args.envs
    envs = []
    worker_count = min(args.envs, args.env_workers)
    pool = ThreadPoolExecutor(max_workers=worker_count) if worker_count > 1 else None
    try:
        for _ in observations:
            envs.append(gym.make("HalfCheetah-v5", max_episode_steps=MAX_EPISODE_STEPS))
        step_durations = [env.unwrapped.dt for env in envs]
        for rollout_idx in range(completed + 1, last_rollout + 1):
            start = perf_counter()
            for idx, env in enumerate(envs):
                if observations[idx] is None:
                    seed = environment_seed(args.seed, (rollout_idx - 1) * args.envs + idx)
                    state, _ = env.reset(seed=seed)
                    observations[idx] = observation_tensor(state, observation_size)

            trajectories = [[] for _ in envs]
            active = list(range(args.envs))
            transitions = 0
            velocity_sum = 0.0
            distance_sum = 0.0
            for _ in range(args.n_rollout):
                raw_states = torch.stack([observations[idx] for idx in active])
                states = stats.normalize(raw_states) if stats is not None else raw_states
                actions, old_log_probs = ppo_model.sample_action(states, generator=generator)
                env_actions = [(envs[idx], action) for idx, action in zip(active, actions.tanh().numpy())]
                if pool is None:
                    results = step_environments(env_actions)
                else:
                    group_size = (len(active) + worker_count - 1) // worker_count
                    groups = (
                        env_actions[offset:offset + group_size]
                        for offset in range(0, len(active), group_size)
                    )
                    results = [result for group in pool.map(step_environments, groups) for result in group]

                next_states = observation_tensor(
                    np.stack([result[0] for result in results]), observation_size
                )
                still_active = []
                for row, (idx, (_, reward, terminated, truncated, info)) in enumerate(zip(active, results)):
                    velocity = float(info["x_velocity"])
                    velocity_sum += velocity
                    distance_sum += velocity * step_durations[idx]
                    trajectories[idx].append((
                        raw_states[row], states[row], next_states[row], actions[row],
                        old_log_probs[row], float(reward), terminated,
                    ))
                    if terminated or truncated:
                        observations[idx] = None
                        completed_episodes += 1
                    else:
                        observations[idx] = next_states[row]
                        still_active.append(idx)
                transitions += len(active)
                active = still_active
                if not active:
                    break

            collected_at = perf_counter()
            raw_states, states, next_states, actions, old_log_probs, rewards, terminated = zip(
                *(transition for trajectory in trajectories for transition in trajectory)
            )
            next_states = torch.stack(next_states)
            if stats is not None:
                next_states = stats.normalize(next_states)
            batch = RolloutBatch(
                torch.stack(states), next_states, torch.stack(actions), torch.stack(old_log_probs),
                torch.tensor(rewards), torch.tensor(terminated), [len(trajectory) for trajectory in trajectories],
            )
            ppo_model.update(batch, generator)
            if stats is not None:
                stats.update(torch.stack(raw_states))
            update_end = perf_counter()

            rollout_return = sum(rewards) / args.envs
            mean_x_velocity = velocity_sum / transitions
            mean_x_distance = distance_sum / args.envs
            recent_returns.append(rollout_return)
            avg_return = sum(recent_returns) / len(recent_returns)
            should_save = rollout_idx % CHECKPOINT_INTERVAL == 0 or rollout_idx == last_rollout
            if should_save:
                state = {
                    "algorithm": "ppo",
                    "actor": ppo_model.actor.state_dict(),
                    "critic": ppo_model.critic.state_dict(),
                    "actor_optimizer": ppo_model.actor_optimizer.state_dict(),
                    "critic_optimizer": ppo_model.critic_optimizer.state_dict(),
                    "generator": generator.get_state(),
                    "observation_stats": stats.state_dict() if stats is not None else None,
                    "observation_size": observation_size,
                    "rollout": rollout_idx,
                    "episodes": completed_episodes,
                    "envs": args.envs,
                    "n_rollout": args.n_rollout,
                    "train_seed": args.seed,
                    "recent_returns": list(recent_returns),
                }
                snapshot = args.checkpoint.with_name(
                    f"n_episode__{completed_episodes:06d}__rollout__{rollout_idx:06d}__{args.checkpoint.name}"
                )
                save_checkpoint(snapshot, state)
                save_checkpoint(args.checkpoint, state)
            elapsed = perf_counter() - start
            logger.log_metrics(
                {
                    "train/return": rollout_return,
                    "train/avg_return": avg_return,
                    "train/x_speed_mps": mean_x_velocity,
                    "train/x_distance_m": mean_x_distance,
                    "train/episodes": completed_episodes,
                    "train/transitions": transitions,
                    "time/collect_seconds": collected_at - start,
                    "time/gae_ppo_seconds": update_end - collected_at,
                    "time/total_seconds": elapsed,
                    "time/steps_per_second": transitions / elapsed,
                },
                step=rollout_idx,
            )
            if should_save:
                writer.flush()
            if rollout_idx == last_rollout or (args.log_every and rollout_idx % args.log_every == 0):
                print(
                    f"Rollout {rollout_idx:5d} | Envs {args.envs} | "
                    f"Episodes {completed_episodes} | Steps {transitions:4d} | "
                    f"Return {rollout_return:8.2f} | Avg {avg_return:8.2f} | "
                    f"X speed {mean_x_velocity:+.2f} m/s | X distance {mean_x_distance:+.2f} m | "
                    f"Collect {collected_at - start:.3f}s | GAE + PPO {update_end - collected_at:.3f}s | "
                    f"Total {elapsed:.3f}s | {transitions / elapsed:.0f} steps/s",
                    flush=True,
                )
    finally:
        writer.close()
        if pool is not None:
            pool.shutdown()
        for env in envs:
            env.close()
