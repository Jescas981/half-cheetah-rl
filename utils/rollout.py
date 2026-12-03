from typing import NamedTuple

import torch


class RolloutBatch(NamedTuple):
    states: torch.Tensor
    next_states: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    lengths: list[int]
