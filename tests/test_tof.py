import mujoco
import numpy as np
from mujoco import mjx


def test_tof_matches_mujoco_raycast():
  """GnociV2Env.get_tof equals MuJoCo's raycast from each ToF site (what a
  <rangefinder> computes) over random poses, wherever that ray hits the floor."""
  from gnoci_v2.sim_mj import constants as consts
  from gnoci_v2.sim_mj.joystick import GnociV2Joystick

  env = GnociV2Joystick()
  m = env.mj_model
  d = mujoco.MjData(m)
  rng = np.random.default_rng(0)
  floor = m.geom(consts.FLOOR_GEOM).id
  geomid = np.zeros(1, np.int32)
  checked = 0
  for _ in range(50):
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    d.qpos[2] = rng.uniform(0.18, 0.3)
    tilt = rng.uniform(-0.5, 0.5, 3)  # roll, pitch, yaw (rad)
    mujoco.mju_euler2Quat(d.qpos[3:7], tilt, "xyz")
    for j in range(m.njnt):
      if m.jnt_limited[j]:
        lo, hi = m.jnt_range[j]
        d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
    mujoco.mj_forward(m, d)

    tof = np.asarray(env.get_tof(mjx.put_data(m, d)))
    for i, site in enumerate(consts.TOF_SITES):
      s = m.site(site)
      if d.site_xpos[s.id][2] < 0:  # below the floor: get_tof goes negative, the raycast misses
        continue
      vec = d.site_xmat[s.id].reshape(3, 3)[:, 2].copy()
      dist = mujoco.mj_ray(m, d, d.site_xpos[s.id], vec, None, 1, s.bodyid[0], geomid)
      if geomid[0] == floor:
        np.testing.assert_allclose(tof[i], dist, atol=1e-5)
        checked += 1
      elif geomid[0] == -1:
        assert tof[i] == -1
  assert checked >= 40


def test_tof_at_home():
  """At home the ToF sites are 20 mm above the floor, pointing straight down."""
  import jax

  from gnoci_v2.sim_mj.joystick import GnociV2Joystick

  env = GnociV2Joystick()
  m = env.mj_model
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
  mujoco.mj_forward(m, d)
  tof = jax.jit(env.get_tof)(mjx.put_data(m, d))
  np.testing.assert_allclose(np.asarray(tof), [0.02, 0.02], atol=1e-4)
