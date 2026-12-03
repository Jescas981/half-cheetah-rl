from copy import deepcopy

import torch
from torch import nn

from models import DuelingQNetwork, FULL_OBSERVATION_SIZE
from utils.replay_buffer import ReplayBuffer


DEFAULT_ACTION_BINS = 3


class DuelingDQN:
    def __init__(self, observation_size=FULL_OBSERVATION_SIZE, *, action_bins=DEFAULT_ACTION_BINS):
        self.observation_size = observation_size
        self.action_bins = action_bins
        levels = torch.linspace(-1.0, 1.0, action_bins)
        self.actions = torch.cartesian_prod(*([levels] * 6))
        self.network = DuelingQNetwork(observation_size, len(self.actions))
        self.target = deepcopy(self.network).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=3e-4)
        self.replay = ReplayBuffer(capacity=50_000, observation_size=observation_size)
        self.gamma = 0.99
        self.batch_size = 128
        self.learning_starts = 1_000
        self.train_every = 4
        self.target_interval = 1_000
        self.exploration_steps = 200_000
        self.final_epsilon = 0.05
        self.initial_beta = 0.4
        self.beta_anneal_steps = 1_000_000

    def importance_beta(self, step):
        fraction = min(step / self.beta_anneal_steps, 1.0)
        return self.initial_beta + fraction * (1.0 - self.initial_beta)

    def epsilon(self, step):
        fraction = min(step / self.exploration_steps, 1.0)
        return 1.0 + fraction * (self.final_epsilon - 1.0)

    @torch.no_grad()
    def select_action(self, state, generator, steps):
        if torch.rand((), generator=generator).item() < self.epsilon(steps):
            return torch.randint(len(self.actions), (), generator=generator).item()
        return self.network(state).argmax().item()

    @torch.no_grad()
    def action_for_eval(self, state):
        return self.actions[self.network(state).argmax()]

    def update(self, generator, steps, normalize):
        if self.replay.size >= self.learning_starts and steps % self.train_every == 0:
            batch, indices, weights = self.replay.sample(
                self.batch_size, generator, self.importance_beta(steps)
            )
            states, actions, rewards, next_states, terminated = batch
            if normalize is not None:
                states, next_states = normalize(states), normalize(next_states)
            with torch.no_grad():
                next_value = self.target(next_states).max(dim=-1).values
                targets = rewards + self.gamma * (~terminated) * next_value
            values = self.network(states).gather(1, actions[:, None]).squeeze(1)
            losses = nn.functional.smooth_l1_loss(values, targets, reduction="none")
            loss = (weights * losses).mean()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), 10.0, error_if_nonfinite=True)
            self.optimizer.step()
            self.replay.update_priorities(indices, targets - values.detach())

        if steps % self.target_interval == 0:
            self.target.load_state_dict(self.network.state_dict())
