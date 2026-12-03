import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, observation_size, alpha=0.6):
        self.states = torch.empty(capacity, observation_size)
        self.next_states = torch.empty_like(self.states)
        self.actions = torch.empty(capacity, dtype=torch.long)
        self.rewards = torch.empty(capacity)
        self.terminated = torch.empty(capacity, dtype=torch.bool)
        self.size = self.cursor = 0
        self.alpha = alpha
        self.max_priority = 1.0
        self.leaf_start = 1 << (capacity - 1).bit_length()
        self.priority_tree = np.zeros(2 * self.leaf_start, dtype=np.float64)

    def add(self, state, action, reward, next_state, terminated):
        index = self.cursor
        self.states[index] = state
        self.next_states[index] = next_state
        self.actions[index] = action
        self.rewards[index] = reward
        self.terminated[index] = terminated
        node = self.leaf_start + index
        self.priority_tree[node] = self.max_priority ** self.alpha
        while node > 1:
            node //= 2
            self.priority_tree[node] = self.priority_tree[2 * node] + self.priority_tree[2 * node + 1]
        self.size = min(self.size + 1, len(self.states))
        self.cursor = (index + 1) % len(self.states)

    def sample(self, count, generator, beta):
        total = self.priority_tree[1]
        masses = torch.rand(count, dtype=torch.float64, generator=generator).numpy() * total
        nodes = np.ones(count, dtype=np.int64)
        while nodes[0] < self.leaf_start:
            left = nodes * 2
            left_mass = self.priority_tree[left]
            right = masses >= left_mass
            masses -= np.where(right, left_mass, 0.0)
            nodes = left + right
        indices = torch.from_numpy(nodes - self.leaf_start)
        probabilities = self.priority_tree[nodes] / total
        weights = (self.size * probabilities) ** -beta
        weights = torch.from_numpy((weights / weights.max()).astype(np.float32))
        batch = tuple(tensor[indices] for tensor in (
            self.states, self.actions, self.rewards, self.next_states, self.terminated,
        ))
        return batch, indices, weights

    def update_priorities(self, indices, td_errors):
        priorities = td_errors.detach().abs().numpy().astype(np.float64) + 1e-6
        self.max_priority = max(self.max_priority, float(priorities.max()))
        nodes = indices.numpy() + self.leaf_start
        # A transition can be drawn more than once in the same minibatch.
        self.priority_tree[nodes] = 0.0
        np.maximum.at(self.priority_tree, nodes, priorities ** self.alpha)
        while nodes[0] > 1:
            nodes = np.unique(nodes // 2)
            self.priority_tree[nodes] = (
                self.priority_tree[2 * nodes] + self.priority_tree[2 * nodes + 1]
            )

    def state_dict(self):
        return {
            "data": [tensor[:self.size].clone() for tensor in (
                self.states, self.actions, self.rewards, self.next_states, self.terminated,
            )],
            "cursor": self.cursor,
            "priority_mass": torch.from_numpy(
                self.priority_tree[self.leaf_start:self.leaf_start + self.size].copy()
            ),
            "max_priority": self.max_priority,
        }

    def load_state_dict(self, state):
        self.size = len(state["data"][0])
        self.cursor = state["cursor"]
        for destination, source in zip(
            (self.states, self.actions, self.rewards, self.next_states, self.terminated),
            state["data"],
        ):
            destination[:self.size].copy_(source)
        self.max_priority = state.get("max_priority", 1.0)
        self.priority_tree.fill(0)
        masses = state.get("priority_mass")
        self.priority_tree[self.leaf_start:self.leaf_start + self.size] = (
            masses.numpy() if masses is not None else 1.0
        )
        level = self.leaf_start // 2
        while level:
            self.priority_tree[level:2 * level] = (
                self.priority_tree[2 * level:4 * level:2]
                + self.priority_tree[2 * level + 1:4 * level:2]
            )
            level //= 2
