"""Run a policy in the sim on the floor with the robot's joystick commands, and plot every observation.

Takes a floor recording from `gnoci run --record`, and runs the same ONNX policy
(models/<model>/policy.onnx) in the training model (scene.xml), starting from
the home keyframe (feet on the floor), with the recording's command at each
step. The observation is built as on the robot (hang_rollout_sim.rollout), with
the sim's true gravity in place of the robot's filter.

  uv run python scripts/floor_rollout_sim.py logs/floor/people-find-goal.npz
  uv run python scripts/floor_rollout_sim.py logs/floor/people-find-goal.npz --action-delay 0.01
  uv run python scripts/floor_rollout_sim.py logs/floor/infinite-effort-dance.npz --window 20 30

Plots all 31 observation values, robot against sim, in <recording>_vs_sim.png
next to the recording, and prints the mean and RMS (about the mean) of each.
Both run closed loop, so they drift apart in phase; compare levels, amplitudes
and frequencies rather than the curves point by point. The robot recording ends
when it falls (or when it was stopped); the sim reports if and when it falls.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from gnoci_v2.control.predict import PolicyRunner
from gnoci_v2.sim_mj.constants import SIM_PATH
from hang_rollout_sim import CTRL_DT, JOINTS, rollout

GROUPS = [
    ("gyro", ["x", "y", "z"], "rad/s"),
    ("gravity", ["x", "y", "z"], "g"),
    ("command", ["vx", "vy", "yaw"], ""),
    ("joint pos - default", JOINTS, "rad"),
    ("joint vel", JOINTS, "rad/s"),
    ("last action", JOINTS, ""),
    ("phase", ["cos_l", "cos_r", "sin_l", "sin_r"], ""),
]
FALL_TILT = 60.0  # Degrees from upright, as the env's termination and `gnoci run`.


def shrink_soles(model, along_mm, across_mm=0.0):
  """Moves each sole's four contact spheres inward: along_mm from the heel and the
  toe each (along the foot), across_mm from each side. A test of feet that
  support less than the model's (soft TPU, rounded edges): the lean test fitted
  about 13 mm less at each end (2026-11-27)."""
  for side in ("left", "right"):
    ids = {(e, s): model.geom(f"{side}_sole_{e}_{s}").id
           for e in ("heel", "toe") for s in ("left", "right")}
    pos = {k: model.geom_pos[i].copy() for k, i in ids.items()}
    along = pos["toe", "left"] - pos["heel", "left"]
    along /= np.linalg.norm(along)
    across = pos["heel", "left"] - pos["heel", "right"]
    across /= np.linalg.norm(across)
    for (e, s), i in ids.items():
      model.geom_pos[i] += (along if e == "heel" else -along) * along_mm / 1000
      model.geom_pos[i] += (-across if s == "left" else across) * across_mm / 1000


def main():
  p = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("real", type=Path, help="A floor recording from `gnoci run --record`.")
  p.add_argument("--model", default=None, help="Default: the recording's.")
  p.add_argument("--action-delay", type=float, default=0.0,
                 help="Seconds from observation to the target taking effect (training: 0-0.03).")
  p.add_argument("--extra", type=float, default=2.0,
                 help="Seconds to keep the sim running after the recording ends (last command).")
  p.add_argument("--window", type=float, nargs=2, default=None, metavar=("START", "END"),
                 help="Only plot this stretch (s); long recordings are unreadable whole."
                      " The stats still cover everything.")
  p.add_argument("--sole-shrink", type=float, default=0.0, metavar="MM",
                 help="Move the sole spheres this far in from the heel and the toe.")
  p.add_argument("--sole-shrink-across", type=float, default=0.0, metavar="MM",
                 help="Move the sole spheres this far in from each side.")
  p.add_argument("--out", type=Path, default=None)
  args = p.parse_args()

  real = dict(np.load(args.real))
  model_name = args.model or str(real["model"])
  policy = PolicyRunner(model_name)
  n_real = len(real["t"])
  steps = n_real + int(round(args.extra / CTRL_DT))
  commands = real["obs"][:, 6:9]
  commands = np.concatenate([commands, np.repeat(commands[-1:], steps - n_real, 0)])

  model = mujoco.MjModel.from_xml_path(str(SIM_PATH / "desc" / "scene.xml"))
  if args.sole_shrink or args.sole_shrink_across:
    shrink_soles(model, args.sole_shrink, args.sole_shrink_across)
    print(f"Soles shrunk {args.sole_shrink:g} mm at each end, {args.sole_shrink_across:g} mm"
          " at each side")
  tilt = []

  def frame_fn(data):
    up = data.xmat[model.body("body_main").id].reshape(3, 3)[2, 2]
    tilt.append(np.degrees(np.arccos(np.clip(up, -1, 1))))

  sim = rollout(model, policy, steps, commands, action_delay=args.action_delay,
                frame_fn=frame_fn)
  tilt = np.array(tilt)
  fell = np.where(tilt > FALL_TILT)[0]
  if len(fell):
    n_sim = fell[0] + 1
    print(f"Sim fell at {n_sim * CTRL_DT:.2f} s (robot recording is {n_real * CTRL_DT:.2f} s)")
  else:
    n_sim = steps
    print(f"Sim didn't fall in {steps * CTRL_DT:.1f} s (robot recording is {n_real * CTRL_DT:.2f} s)")
  t_real = real["t"] - real["t"][0]
  t_sim = sim["t"][:n_sim]

  print(f"\n{'':<28}{'robot mean':>11}{'sim mean':>10}{'robot rms':>11}{'sim rms':>9}")
  i = 0
  for group, names, _ in GROUPS:
    for name in names:
      r, s = real["obs"][:, i], sim["obs"][:n_sim, i]
      print(f"{group + ' ' + name:<28}{r.mean():11.3f}{s.mean():10.3f}{r.std():11.3f}{s.std():9.3f}")
      i += 1

  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  ncol = 6
  fig, axes = plt.subplots(len(GROUPS), ncol, figsize=(26, 3 * len(GROUPS)), sharex=True)
  i = 0
  for row, (group, names, unit) in enumerate(GROUPS):
    for col in range(ncol):
      ax = axes[row, col]
      if col >= len(names):
        ax.axis("off")
        continue
      ax.plot(t_real, real["obs"][:, i], color="C1", lw=1, label="robot")
      ax.plot(t_sim, sim["obs"][:n_sim, i], color="C0", lw=1, label="sim")
      if group == "last action":
        ax.plot(t_real, real["target"][:, col] / float(real["action_scale"]), color="C1",
                lw=0.6, ls=":", label="robot sent (clamped)")
      ax.set_title(f"{group}: {names[col]}", fontsize=9)
      ax.set_ylabel(unit, fontsize=8)
      ax.grid(alpha=0.3)
      ax.tick_params(labelsize=7)
      i += 1
  axes[0, 0].legend(fontsize=7)
  axes[5, 0].legend(fontsize=7)
  for ax in axes[-1]:
    ax.set_xlabel("time (s)")
  if args.window:
    axes[0, 0].set_xlim(*args.window)
    for ax in axes.flat:  # Rescale y to the window.
      for line in ax.get_lines():
        x, y = line.get_data()
        inside = (x >= args.window[0]) & (x <= args.window[1])
        line.set_data(x[inside], y[inside])
      ax.relim()
      ax.autoscale_view(scalex=False)
  fig.suptitle(f"{args.real.name}: robot vs sim ({model_name}, floor, recorded commands,"
               f" action delay {1000 * args.action_delay:g} ms, soles shrunk {args.sole_shrink:g}"
               f"/{args.sole_shrink_across:g} mm; sim gravity is true, robot's"
               f" is its filter)")
  fig.tight_layout()
  suffix = f"_{args.window[0]:g}-{args.window[1]:g}s" if args.window else ""
  if args.sole_shrink or args.sole_shrink_across:
    suffix = f"_soles{args.sole_shrink:g}-{args.sole_shrink_across:g}" + suffix
  out = args.out or args.real.with_name(args.real.stem + "_vs_sim" + suffix + ".png")
  fig.savefig(out, dpi=90)
  print(f"\nSaved {out}")


if __name__ == "__main__":
  main()
