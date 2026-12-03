from time import perf_counter, sleep
from typing import NamedTuple

import gymnasium as gym
import torch

from models import FULL_OBSERVATION_SIZE
from train.common import MAX_EPISODE_STEPS, observation_tensor


class EpisodeResult(NamedTuple):
    total_reward: float
    net_distance: float
    ever_inverted: bool


@torch.no_grad()
def run_episode(actor, env, stats, seed, *, playback_speed=None,
                observation_size=FULL_OBSERVATION_SIZE, action_fn=None):
    observation, _ = env.reset(seed=seed)
    simulation = env.unwrapped
    step_duration = simulation.dt
    playback_interval = step_duration / playback_speed if playback_speed is not None else None
    total_reward = net_distance = 0.0
    ever_inverted = False

    while True:
        started_at = perf_counter() if playback_interval is not None else None
        state = observation_tensor(observation, observation_size)
        if stats is not None:
            state = stats.normalize(state)
        if action_fn is None:
            mu, _ = actor(state)
            action = mu.tanh()
        else:
            action = action_fn(state)
        observation, reward, terminated, truncated, info = env.step(action.numpy())

        total_reward += reward
        net_distance += info["x_velocity"] * step_duration
        ever_inverted |= bool(simulation.data.body("torso").xmat[8] < 0.0)
        if playback_interval is not None:
            remaining = playback_interval - (perf_counter() - started_at)
            if remaining > 0:
                sleep(remaining)
        if terminated or truncated:
            return EpisodeResult(total_reward, net_distance, ever_inverted)


def evaluate(actor, stats, seeds, *, render=False, playback_speed=None,
             observation_size=FULL_OBSERVATION_SIZE, action_fn=None):
    actor.eval()
    env = gym.make(
        "HalfCheetah-v5",
        max_episode_steps=MAX_EPISODE_STEPS,
        render_mode="human" if render else None,
    )
    try:
        results = [
            run_episode(
                actor, env, stats, seed, playback_speed=playback_speed if render else None,
                observation_size=observation_size, action_fn=action_fn,
            )
            for seed in seeds
        ]
    finally:
        env.close()

    count = len(results)
    mean_return = sum(result.total_reward for result in results) / count
    mean_distance = sum(result.net_distance for result in results) / count
    print(f"Evaluation return: {mean_return:.2f} | Mean distance: {mean_distance:.2f} m")
    if not render:
        upright_forward = sum(result.net_distance > 0 and not result.ever_inverted for result in results)
        inversions = sum(result.ever_inverted for result in results)
        backward = sum(result.net_distance < 0 for result in results)
        print(
            f"Seeds {seeds[0]}–{seeds[-1]} | "
            f"Forward without inversion {upright_forward}/{count} | "
            f"Inverted {inversions}/{count} | Backward {backward}/{count}"
        )
