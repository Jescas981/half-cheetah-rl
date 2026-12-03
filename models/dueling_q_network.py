from torch import nn


class DuelingQNetwork(nn.Module):
    def __init__(self, observation_size, action_count):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(observation_size, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.value = nn.Linear(64, 1)
        self.advantages = nn.Linear(64, action_count)

    def forward(self, observation):
        features = self.features(observation)
        advantages = self.advantages(features)
        return self.value(features) + advantages - advantages.mean(dim=-1, keepdim=True)
