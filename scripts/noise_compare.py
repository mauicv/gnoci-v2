"""Plot the observation noise the robot really has against the noise training adds.

Training (joystick.py, noise_config) adds independent uniform noise to the gyro,
gravity, joint angles and joint velocities at every control step. This shows
that distribution next to the robot's, for each of those 18 observation values:

  robot still    lean_test.py recordings (logs/lean/robot-*.npz): leaning at
                 0.01 rad/s, so nearly still. The last second before the tip is
                 left out.
  robot walking  a floor recording (gnoci run --record).
  sim walking    the same policy and commands in the sim (floor_rollout_sim),
                 without noise, so its spread is real fast motion, not noise.

Each is the reading minus a smoothed copy of itself (Savitzky-Golay, --window
steps, order 2), which keeps roughly what's faster than 5 Hz at the default 7:
the slow lean or gait is removed and the step-to-step noise stays. On the
walking robot, that includes fast real motion (foot impacts); the sim walking
curve shows how much of it to expect without noise.

  uv run python scripts/noise_compare.py
  uv run python scripts/noise_compare.py --walk logs/floor/people-find-goal.npz

Writes <walk>_noise.png next to the walking recording and prints the standard
deviations (the training noise's is scale / sqrt(3) raw; it's also shown put
through the same smoothing, which takes out part of it, for a like-for-like
comparison).
"""

import argparse
import glob
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import savgol_filter

from gnoci_v2.control.predict import PolicyRunner
from gnoci_v2.sim_mj import joystick
from gnoci_v2.sim_mj.constants import SIM_PATH
from hang_rollout_sim import JOINTS, rollout

GYRO, GRAVITY, JOINT_POS, JOINT_VEL = slice(0, 3), slice(3, 6), slice(9, 15), slice(15, 21)


def training_noise():
  """The training noise's half-width for each of the 18 values, and the group rows."""
  scales = joystick.default_config().noise_config.scales
  level = joystick.default_config().noise_config.level
  pos = [scales.knee_pos if "knee" in j else scales.hip_pos for j in JOINTS]
  rows = [
      ("gyro", ["x", "y", "z"], GYRO, [scales.gyro] * 3, "rad/s"),
      ("gravity", ["x", "y", "z"], GRAVITY, [scales.gravity] * 3, "g"),
      ("joint pos", JOINTS, JOINT_POS, pos, "rad"),
      ("joint vel", JOINTS, JOINT_VEL, [scales.joint_vel] * 6, "rad/s"),
  ]
  return [(g, n, s, level * np.array(h), u) for g, n, s, h, u in rows]


def residual(x, window):
  return x - savgol_filter(x, window, 2, axis=0)


def still_residuals(paths, window):
  out = []
  for path in paths:
    d = np.load(path)
    if bool(d.get("sim", False)):
      continue
    idx = np.where(d["phase"] == 1)[0][:-50]  # Not the last second, when it tips.
    if len(idx) > 4 * window:
      out.append(residual(d["obs"][idx], window))
  return np.concatenate(out) if out else None


def sim_walk(real):
  policy = PolicyRunner(str(real["model"]))
  model = mujoco.MjModel.from_xml_path(str(SIM_PATH / "desc" / "scene.xml"))
  return rollout(model, policy, len(real["t"]), real["obs"][:, 6:9])["obs"]


def main():
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--walk", type=Path, default=Path("logs/floor/infinite-effort-dance.npz"))
  p.add_argument("--still", nargs="*", default=sorted(glob.glob("logs/lean/robot-*.npz")))
  p.add_argument("--window", type=int, default=7, help="Smoothing window, control steps (odd).")
  p.add_argument("--out", type=Path, default=None)
  args = p.parse_args()

  real = dict(np.load(args.walk))
  sets = {
      "robot still": still_residuals(args.still, args.window),
      "robot walking": residual(real["obs"], args.window),
      "sim walking, no noise": residual(sim_walk(real), args.window),
  }
  colours = {"robot still": "C2", "robot walking": "C1", "sim walking, no noise": "C0"}
  rows = training_noise()
  # The training noise through the same smoothing, for a like-for-like spread.
  rng = np.random.default_rng(0)
  white = residual(rng.uniform(-1, 1, (20000, 1)), args.window)[:, 0]

  print(f"Standard deviations ({args.window}-step Savitzky-Golay residual):")
  print(f"{'':<24}{'training':>10}{'(smoothed)':>10}" + "".join(f"{k:>23}" for k in sets))
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  fig, axes = plt.subplots(len(rows), 6, figsize=(26, 4.2 * len(rows)))
  for r, (group, names, sl, half, unit) in enumerate(rows):
    for c in range(6):
      ax = axes[r, c]
      if c >= len(names):
        ax.axis("off")
        continue
      h = half[c]
      lim = 2.0 * h
      bins = np.linspace(-lim, lim, 81)
      line = f"{group + ' ' + names[c]:<24}{h / np.sqrt(3):10.4f}{h * white.std():10.4f}"
      # The training noise: uniform on [-h, h], raw and through the same smoothing.
      ax.fill_between([-h, -h, h, h], [0, 1 / (2 * h), 1 / (2 * h), 0], color="0.85",
                      label=f"training noise ±{h:g} (std {h / np.sqrt(3):.3g})")
      ax.hist(np.clip(h * white, -lim, lim), bins=bins, density=True, histtype="step",
              lw=1.2, ls="--", color="0.4",
              label=f"training noise, smoothed like the rest (std {h * white.std():.3g})")
      for name, res in sets.items():
        if res is None:
          line += f"{'-':>23}"
          continue
        x = res[:, sl][:, c]
        std = x.std()
        line += f"{std:23.4f}"
        ax.hist(np.clip(x, -lim, lim), bins=bins, density=True, histtype="step", lw=1.5,
                color=colours[name], label=f"{name} (std {std:.3g})")
      print(line)
      ax.set_yscale("log")
      ax.set_ylim(bottom=0.02 / h)
      ax.set_title(f"{group}: {names[c]}", fontsize=10)
      ax.set_xlabel(f"{unit} (clipped to ±{lim:g})", fontsize=8)
      ax.tick_params(labelsize=7)
      ax.grid(alpha=0.3)
      ax.legend(fontsize=7, loc="lower center")
  fig.suptitle(f"Observation noise: training vs robot ({args.walk.name}, {len(args.still)}"
               f" lean recordings). Each is the reading minus its {args.window}-step"
               " Savitzky-Golay smoothing, probability density on a log scale.")
  fig.tight_layout()
  out = args.out or args.walk.with_name(args.walk.stem + "_noise.png")
  fig.savefig(out, dpi=80)
  print(f"\nSaved {out}")


if __name__ == "__main__":
  main()
