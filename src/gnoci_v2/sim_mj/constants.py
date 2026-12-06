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

"""Constants for Gnoci V2."""

from etils import epath
import pathlib
from mujoco_playground._src import mjx_env

SIM_PATH = pathlib.Path(__file__).parent
# The robot's STL meshes, shared with anything else that needs the geometry.
# desc/robot.xml points here with meshdir.
STL_PATH = SIM_PATH.parent / "stls"

FEET_SITES = [
    "l_foot",
    "r_foot",
]

# Each sole is four spheres (see scripts/import_onshape.py).
SOLE_SPHERES = ["heel_right", "heel_left", "toe_right", "toe_left"]

LEFT_FEET_GEOMS = [f"left_sole_{s}" for s in SOLE_SPHERES]

RIGHT_FEET_GEOMS = [f"right_sole_{s}" for s in SOLE_SPHERES]

FEET_GEOMS = LEFT_FEET_GEOMS + RIGHT_FEET_GEOMS

FEET_POS_SENSOR = [f"{site}_pos" for site in FEET_SITES]

# Foot ToF distance sensors: each site's +z axis is the ray. Read with
# GnociV2Env.get_tof, not a <rangefinder>: MJX raycasts a rangefinder against every
# mesh triangle in the model, which made a step about 120x slower.
TOF_SITES = ["l_tof", "r_tof"]

FLOOR_GEOM = "floor"

ROOT_BODY = "body_main"

GRAVITY_SENSOR = "upvector"
GLOBAL_LINVEL_SENSOR = "global_linvel"
GLOBAL_ANGVEL_SENSOR = "global_angvel"
LOCAL_LINVEL_SENSOR = "local_linvel"
ACCELEROMETER_SENSOR = "accelerometer"
GYRO_SENSOR = "gyro"