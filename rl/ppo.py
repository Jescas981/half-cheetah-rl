import torch

from models import FULL_OBSERVATION_SIZE, Actor, Critic
from utils.rollout import RolloutBatch


ADVANTAGE_EPSILON = 1e-8
MAX_EPOCH_LOG_RATIO = 10.0
MINIBATCH_LOG_RATIO_LIMIT = 20.0


class PPO:
    def __init__(
        self,
        *,
        observation_size=FULL_OBSERVATION_SIZE,
        gamma=0.99,
        lambda_gae=0.95,
        clip_epsilon=0.2,
        target_kl=0.03,
        max_grad_norm=0.5,
        epochs=10,
        minibatch_size=512,
        learning_rate=3e-4,
    ):
        self.observation_size = observation_size
        self.actor = Actor(observation_size)
        self.critic = Critic(observation_size)
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.gamma = gamma
        self.lambda_gae = lambda_gae
        self.clip_epsilon = clip_epsilon
        self.target_kl = target_kl
        self.max_grad_norm = max_grad_norm
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)

    @torch.no_grad()
    def sample_action(self, obs, generator):
        mu, logsigma = self.actor(obs)
        sigma = logsigma.exp()
        noise = torch.randn(
            mu.shape, dtype=mu.dtype, device=mu.device, generator=generator
        )
        action = (mu + sigma * noise).detach()
        log_prob = torch.distributions.Normal(mu, sigma).log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate_action(self, obs, action):
        mu, logsigma = self.actor(obs)
        sigma = logsigma.exp()
        dist = torch.distributions.Normal(mu, sigma)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return log_prob

    def update(self, batch: RolloutBatch, generator):
        states, next_states, actions, old_log_probs, rewards, terminated, _ = batch
        with torch.no_grad():
            values = self.critic(states).squeeze(-1)
            next_values = self.critic(next_states).squeeze(-1)
            deltas = rewards + self.gamma * (~terminated) * next_values - values
            advantages = torch.empty_like(deltas)
            offset = 0
            for length in batch.lengths:
                gae = 0.0
                end = offset + length
                for index in range(end - 1, offset - 1, -1):
                    gae = deltas[index] + self.gamma * self.lambda_gae * gae
                    advantages[index] = gae
                offset = end
            targets = advantages + values
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + ADVANTAGE_EPSILON
            )

        for _ in range(self.epochs):
            with torch.no_grad():
                log_ratio = self.evaluate_action(states, actions) - old_log_probs
                if not torch.isfinite(log_ratio).all() or log_ratio.max() > MAX_EPOCH_LOG_RATIO:
                    break
                if (log_ratio.expm1() - log_ratio).mean() > self.target_kl:
                    break
            indices = torch.randperm(len(states), generator=generator)
            for batch_indices in indices.split(self.minibatch_size):
                log_ratio = self.evaluate_action(states[batch_indices], actions[batch_indices]) - old_log_probs[batch_indices]
                ratio = log_ratio.clamp(-MINIBATCH_LOG_RATIO_LIMIT, MINIBATCH_LOG_RATIO_LIMIT).exp()
                clipped_ratio = ratio.clamp(1 - self.clip_epsilon, 1 + self.clip_epsilon)
                advantage = advantages[batch_indices]
                actor_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage).mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                self.actor_optimizer.step()

                value = self.critic(states[batch_indices]).squeeze(-1)
                critic_loss = torch.nn.functional.mse_loss(value, targets[batch_indices])
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm, error_if_nonfinite=True)
                self.critic_optimizer.step()
