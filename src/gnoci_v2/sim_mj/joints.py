"""Where the six leg joints live in qpos and qvel, with their gear slack.

Each servo joint in robot.xml is followed by a passive `{joint}_backlash` joint
(as in Open Duck Mini): the actuator drives the servo joint, and the link after
it can turn a little further either way, up to the backlash joint's range. The
servo's encoder is on its output shaft, so what the robot reads is the sum of
the two; the rewards and limits use the servo joint alone.

Works with plain mujoco (numpy) and MJX (jax) arrays alike, and with a model
that has no backlash joints (e.g. one built without them), where the slack is
just left out.
"""

import numpy as np

JOINTS = ["left_hip_lat", "left_hip", "left_knee", "right_hip_lat", "right_hip", "right_knee"]
BACKLASH_SUFFIX = "_backlash"


class JointIndex:
  """qpos/qvel addresses of the leg joints (actuator order) and of their slack."""

  def __init__(self, model, joints=JOINTS):
    ids = [model.joint(j).id for j in joints]
    self.ids = np.array(ids)
    self.qpos = np.array([model.jnt_qposadr[i] for i in ids])
    self.dof = np.array([model.jnt_dofadr[i] for i in ids])
    names = {model.joint(i).name for i in range(model.njnt)}
    present = [j + BACKLASH_SUFFIX in names for j in joints]
    if any(present) and not all(present):
      raise ValueError(f"Only some joints have a backlash joint: {present}")
    self.has_backlash = all(present)
    if self.has_backlash:
      slack = [model.joint(j + BACKLASH_SUFFIX).id for j in joints]
      self.backlash_qpos = np.array([model.jnt_qposadr[i] for i in slack])
      self.backlash_dof = np.array([model.jnt_dofadr[i] for i in slack])

  def angles(self, qpos):
    """What the servos read: servo joint + slack."""
    q = qpos[self.qpos]
    return q + qpos[self.backlash_qpos] if self.has_backlash else q

  def velocities(self, qvel):
    v = qvel[self.dof]
    return v + qvel[self.backlash_dof] if self.has_backlash else v
