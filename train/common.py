from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from models import FULL_OBSERVATION_SIZE


MAX_EPISODE_STEPS = 1000
CHECKPOINT_INTERVAL = 100


def environment_seed(training_seed, reset_index):
    if training_seed is None:
        return 42 + reset_index
    return (training_seed << 32) + reset_index


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def training_logger(checkpoint_path, completed):
    try:
        from pytorch_lightning.loggers import TensorBoardLogger
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install the training dependencies with: python -m pip install -r requirements.txt") from exc

    logger = TensorBoardLogger(
        save_dir=checkpoint_path.parent,
        name="",
        version="",
        purge_step=completed + 1,
    )
    print(f"TensorBoard logs: {logger.log_dir}", flush=True)
    return logger


class ObservationStats:
    def __init__(self, state=None, *, observation_size=FULL_OBSERVATION_SIZE):
        self.count = 0
        self.mean = torch.zeros(observation_size)
        self.variance = torch.ones(observation_size)
        if state is not None:
            self.count = state["count"]
            self.mean = state["mean"]
            self.variance = state["variance"]

    def normalize(self, observations):
        return ((observations - self.mean) / self.variance.clamp_min(1e-6).sqrt()).clamp(-10, 10)

    def update(self, observations):
        count = len(observations)
        mean = observations.mean(dim=0)
        variance = observations.var(dim=0, unbiased=False)
        total = self.count + count
        delta = mean - self.mean
        self.variance = (
            self.count * self.variance + count * variance
            + delta.square() * (self.count * count / total)
        ) / total
        self.mean = self.mean + delta * (count / total)
        self.count = total

    def state_dict(self):
        return {"count": self.count, "mean": self.mean, "variance": self.variance}


def observation_tensor(observation, observation_size):
    # HalfCheetah places its nine velocity components at the end of the observation.
    return torch.as_tensor(observation[..., -observation_size:], dtype=torch.float32)
