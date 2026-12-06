# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Base classes for Berkeley Humanoid."""

from typing import Any, Dict, Optional, Union

from etils import epath
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx

from mujoco_playground._src import mjx_env
from gnoci_v2.sim_mj import constants as consts


def get_assets() -> Dict[str, bytes]:
  assets = {}
  path = consts.SIM_PATH / "desc"
  mjx_env.update_assets(assets, path, "*.xml")
  mjx_env.update_assets(assets, consts.STL_PATH)
  return assets


class GnociV2Env(mjx_env.MjxEnv):
  """Base class for Gnoci V2 environments."""

  def __init__(
      self,
      config: config_dict.ConfigDict,
      xml_path: str = consts.SIM_PATH / "desc" / "scene.xml",
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ) -> None:
    super().__init__(config, config_overrides)

    self._model_assets = get_assets()
    self._mj_model = mujoco.MjModel.from_xml_string(
        epath.Path(xml_path).read_text(), assets=self._model_assets
    )
    self._mj_model.opt.timestep = self.sim_dt

    self._mj_model.vis.global_.offwidth = 3840
    self._mj_model.vis.global_.offheight = 2160

    self._mjx_model = mjx.put_model(self._mj_model)
    self._xml_path = xml_path

    self._tof_site_ids = jp.array(
        [self._mj_model.site(s).id for s in consts.TOF_SITES]
    )
    self._floor_z = float(self._mj_model.geom(consts.FLOOR_GEOM).pos[2])


  # Sensor readings.
  def get_gravity(self, data: mjx.Data) -> jax.Array:
    """Return the gravity vector in the world frame."""
    return mjx_env.get_sensor_data(self.mj_model, data, consts.GRAVITY_SENSOR)

  def get_global_linvel(self, data: mjx.Data) -> jax.Array:
    """Return the linear velocity of the robot in the world frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, consts.GLOBAL_LINVEL_SENSOR
    )

  def get_global_angvel(self, data: mjx.Data) -> jax.Array:
    """Return the angular velocity of the robot in the world frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, consts.GLOBAL_ANGVEL_SENSOR
    )

  def get_local_linvel(self, data: mjx.Data) -> jax.Array:
    """Return the linear velocity of the robot in the local frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, consts.LOCAL_LINVEL_SENSOR
    )

  def get_accelerometer(self, data: mjx.Data) -> jax.Array:
    """Return the accelerometer readings in the local frame."""
    return mjx_env.get_sensor_data(
        self.mj_model, data, consts.ACCELEROMETER_SENSOR
    )

  def get_gyro(self, data: mjx.Data) -> jax.Array:
    """Return the gyroscope readings in the local frame."""
    return mjx_env.get_sensor_data(self.mj_model, data, consts.GYRO_SENSOR)

  def get_feet_pos(self, data: mjx.Data) -> jax.Array:
    """Return the position of the feet in the world frame."""
    return jp.vstack([
        mjx_env.get_sensor_data(self.mj_model, data, sensor_name)
        for sensor_name in consts.FEET_POS_SENSOR
    ])

  def get_tof(self, data: mjx.Data) -> jax.Array:
    """(2,) foot ToF distances (left, right): from each ToF site along its +z axis to
    the floor plane, or -1 when the ray points level or up, as a MuJoCo rangefinder.

    A single ray against the floor only: the same as a rangefinder on the flat floor
    unless another part of the robot (the other foot) is in the ray's way. A site below
    the floor gives a negative distance (a rangefinder gives -1 there).
    """
    pos = data.site_xpos[self._tof_site_ids]  # (2, 3)
    ray = data.site_xmat[self._tof_site_ids].reshape(-1, 3, 3)[:, :, 2]  # (2, 3) +z axes
    down = -ray[:, 2]
    hit = down > 1e-6
    return jp.where(hit, (pos[:, 2] - self._floor_z) / jp.where(hit, down, 1.0), -1.0)

  # Accessors.

  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return self._mjx_model.nu

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model