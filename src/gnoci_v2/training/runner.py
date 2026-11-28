"""Runs training and evaluation loop for GnociV2."""

import argparse
import os

# Hide XLA C++ warnings, e.g. "Assume version compatibility" logged for every
# executable loaded from the persistent compilation cache. Errors still show.
# Must be set before jax is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from gnoci_v2.sim_mj import randomize
from gnoci_v2.training.runner_base import BaseRunner
from gnoci_v2.sim_mj import joystick


class GnociV2Runner(BaseRunner):

    def __init__(self, args):
        super().__init__(args)
        available_envs = {
            "joystick": (joystick, joystick.GnociV2Joystick),
            # "standing": (standing, standing.Standing),
        }
        if args.env not in available_envs:
            raise ValueError(f"Unknown env {args.env}")

        self.env_file = available_envs[args.env]

        self.env_config = self.env_file[0].default_config()
        self.env = self.env_file[1](task=args.task)
        self.eval_env = self.env_file[1](task=args.task)
        self.randomizer = randomize.domain_randomize
        self.action_size = self.env.action_size
        self.obs_size = int(
            self.env.observation_size["state"][0]
        )  # 0: state 1: privileged_state
        self.restore_checkpoint_path = args.restore_checkpoint_path
        print(f"Observation size: {self.obs_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GnociV2 Runner Script")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="checkpoints",
        help="Where to save the checkpoints",
    )
    # parser.add_argument("--num_timesteps", type=int, default=300000000)
    parser.add_argument("--num_timesteps", type=int, default=150000000)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="PPO random seed; change it to get a different run from the same code",
    )
    parser.add_argument("--env", type=str, default="joystick", help="env")
    parser.add_argument("--task", type=str, default="flat_terrain", help="Task to run")
    parser.add_argument(
        "--restore_checkpoint_path",
        type=str,
        default=None,
        help="Resume training from this checkpoint",
    )
    parser.add_argument(
        "--video_steps",
        type=int,
        default=500,
        help="Control steps in the rollout video saved with each checkpoint, split between forward, sideways and turn segments (0 disables)",
    )
    # parser.add_argument(
    #     "--debug", action="store_true", help="Run in debug mode with minimal parameters"
    # )
    args = parser.parse_args()

    runner = GnociV2Runner(args)

    runner.train()


if __name__ == "__main__":
    main()