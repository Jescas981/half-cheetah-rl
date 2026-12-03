import math

from torch import nn


FULL_OBSERVATION_SIZE = 17
VELOCITY_OBSERVATION_SIZE = 9


class Actor(nn.Module):
    def __init__(self, observation_size=FULL_OBSERVATION_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features=observation_size, out_features=32),
            nn.SiLU(),
        )

        self.mu_head = nn.Linear(in_features=32, out_features=6)
        self.logsigma_head = nn.Linear(in_features=32, out_features=6)
        nn.init.zeros_(self.logsigma_head.weight)
        nn.init.constant_(self.logsigma_head.bias, math.log(0.5))

    def forward(self, state):
        feats = self.net(state)
        return self.mu_head(feats), self.logsigma_head(feats)


class Critic(nn.Module):
    def __init__(self, observation_size=FULL_OBSERVATION_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features=observation_size, out_features=32),
            nn.SiLU(),
            nn.Linear(in_features=32, out_features=1)
        )

    def forward(self, state):
        return self.net(state)
