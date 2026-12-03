"""Run the HalfCheetah training experiments sequentially and resume from checkpoints."""

import argparse
import fcntl
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "experiments" / "checkpoints"
TRANSITIONS_PER_ROLLOUT = 800
CONFIGURATIONS = (
    ("ppo", 8, False),
    ("ppo", 8, True),
    ("dueling-dqn", 1, False),
    ("dueling-dqn", 1, True),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--transitions", type=int, default=2_960_000,
                        help="Training transitions per run, as a positive multiple of 8000.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without training.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be distinct integers from 0 to 4294967295")
    # Each HalfCheetah episode lasts 1000 steps; align budgets with PPO's eight environments.
    if args.transitions < 8000 or args.transitions % 8000:
        parser.error("--transitions must be a positive multiple of 8000")

    commands = []
    for seed in args.seeds:
        for algorithm, envs, velocity_only in CONFIGURATIONS:
            observation = "velocity" if velocity_only else "full"
            name = f"{algorithm}_{observation}_seed{seed}"
            checkpoint = CHECKPOINTS / "tensorboard" / name / f"{name}.pt"
            total_rollouts = args.transitions // TRANSITIONS_PER_ROLLOUT
            command = [
                sys.executable, str(ROOT / "main.py"), "--train", "--algorithm", algorithm,
                "--seed", str(seed), "--envs", str(envs),
                "--n-rollout", str(TRANSITIONS_PER_ROLLOUT // envs),
                "--total-rollouts", str(total_rollouts), "--checkpoint", str(checkpoint),
            ]
            if algorithm == "dueling-dqn":
                command.append("--rollout-across-episodes")
            if velocity_only:
                command.append("--velocity-only")
            commands.append((name, command))

    if args.dry_run:
        for _, command in commands:
            print(shlex.join(command))
        return 0

    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    with (CHECKPOINTS / ".queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another experiment queue is already running.", file=sys.stderr)
            return 1
        for index, (name, command) in enumerate(commands, 1):
            print(f"[{index}/{len(commands)}] {name}", flush=True)
            try:
                subprocess.run(command, cwd=ROOT, check=True, pass_fds=(lock.fileno(),))
            except KeyboardInterrupt:
                print("Queue interrupted. Rerun the same command to resume.", file=sys.stderr)
                return 130
            except subprocess.CalledProcessError as error:
                print(f"{name} exited with status {error.returncode}. Rerun the queue to resume.",
                      file=sys.stderr)
                return error.returncode if error.returncode > 0 else 128 - error.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
