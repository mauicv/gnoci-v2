from gnoci_v2.control.imu_hwi import IMUHWI
from gnoci_v2.control.joystick_hwi import JoystickHWI
from gnoci_v2.control.contact_hwi import ContactHWI
from gnoci_v2.control.servo_hwi import ServoHWI
from gnoci_v2.control.loop import Loop
from gnoci_v2.control.predict import DEFAULT_MODEL, PolicyRunner

import numpy as np
import time

# Stop if the newest IMU reading is older than this, in seconds (5 IMU ticks).
IMU_MAX_AGE = 0.05

# Gait cycles per second. Training samples U(1.65, 1.85) per episode, so use the middle.
GAIT_FREQ = 1.75

# Stop when the filter's tilt has been over fall_tilt for this many control
# steps (0.1 s), so one bad reading (an impact jolts the filter) doesn't stop it.
FALL_STEPS = 5

# With --verbose, print the action and timing every this many steps (5 times a second).
PRINT_EVERY = 10


class Main:
    control_freq = 50

    def __init__(
            self,
            model_name=DEFAULT_MODEL,
            close_loop=False,
            torque_off=False,
            verbose=False,
            fall_tilt=60.0,
            joystick_hwi=None,
        ):
        # Load the policy first: a wrong model name fails before any hardware opens.

        self.policy = PolicyRunner(model_name)
        self.joystick_hwi = joystick_hwi if joystick_hwi is not None else JoystickHWI()
        self.contact_hwi = ContactHWI()
        self.servo_hwi = ServoHWI()
        self.last_action = np.zeros(6)
        # Phase advance per control step, in radians.
        self.phase_dt = 2 * np.pi * GAIT_FREQ / self.control_freq
        self.dt = 1 / self.control_freq
        self.reset_phase()
        self.close_loop = close_loop
        self.torque_off = torque_off
        self.verbose = verbose
        # Degrees from upright at which the robot counts as fallen; None or 0
        # never stops. Training ends an episode at 60.
        self.fall_tilt = fall_tilt
        # The filter's gravity at the latest observation.
        self.gravity = None
        # The accelerometer (g, offsets removed) at the latest observation.
        self.accel = None
        # (gyro, accel, gravity, perf_counter time of the reading), or None before the first.
        self.imu_data = None
        self.imu_hwi = IMUHWI(dt=0.00333333)

        def read_imu():
            gyro, accel, gravity = self.imu_hwi.read_full()
            # One assignment, so the main thread never sees a half-updated reading.
            self.imu_data = (gyro, accel, gravity, time.perf_counter())

        self.imu_loop = Loop(
            func=read_imu,
            hz=300,
        )
        self.ready = False

    def init_main_process(self):
        # Start the IMU first, so its filter settles while the servos move home.
        self.imu_loop.start()
        self.servo_hwi.init_servos()  # Blocks until the servos reach home.
        self.get_imu()  # Fails here, before walking, if the IMU isn't running.
        self.reset_phase()
        self.last_action = np.zeros(6)  # As a training episode starts.
        if self.torque_off:
            self.servo_hwi.disable()
        self.ready = True

    def get_imu(self):
        """Returns the latest (gyro, accel, gravity). Raises if the IMU thread has stopped."""
        if self.imu_loop.failed:
            raise RuntimeError("The IMU loop failed, see the traceback above")
        if self.imu_data is None:
            raise RuntimeError("No IMU reading yet")
        gyro, accel, gravity, timestamp = self.imu_data
        age = time.perf_counter() - timestamp
        if age > IMU_MAX_AGE:
            raise RuntimeError(f"IMU reading is stale ({age * 1000:.0f} ms old)")
        return gyro, accel, gravity

    def reset_phase(self):
        """Starts the gait cycle as training did: [left, right], half a cycle apart."""
        self.phase = np.array([0.0, np.pi])

    def step_phase(self):
        """Returns the phase obs [cos_l, cos_r, sin_l, sin_r], then advances one step.

        Call once per control step. Matches joystick.py: the obs uses the phase
        before it advances, and it keeps advancing even with a zero command.
        """
        phase_obs = np.concatenate([np.cos(self.phase), np.sin(self.phase)])
        # Wrap to [-pi, pi), the same as the sim.
        self.phase = np.fmod(self.phase + self.phase_dt + np.pi, 2 * np.pi) - np.pi
        return phase_obs

    def get_observation(self):
        gyro, self.accel, self.gravity = self.get_imu()
        joystick_data = self.joystick_hwi.read()
        joint_pos = self.servo_hwi.get_positions()
        joint_vel = self.servo_hwi.get_velocities()
        last_actions = self.last_action
        phase_obs = self.step_phase()
        return np.concatenate((
            gyro,
            self.gravity,
            joystick_data,
            joint_pos,
            joint_vel,
            last_actions,
            phase_obs
        ))

    def read_voltages(self):
        """The servos' supply voltages, or NaNs if the read fails: it's only for the record."""
        try:
            return self.servo_hwi.get_voltages()
        except RuntimeError as error:
            print(f"Voltage read failed: {error}")
            return np.full(len(self.servo_hwi.SERVO_IDS), np.nan)

    def tilt(self):
        """Degrees from upright, from the filter's gravity at the latest observation."""
        return float(np.degrees(np.arccos(np.clip(-self.gravity[2], -1.0, 1.0))))

    def start(self, channel=None, recorder=None, should_stop=None):
        """Runs the control loop until interrupted, or until the robot falls.

        recorder: a Recorder that gets every step's observation, action, target
        and the filter's gravity.
        should_stop: optional function, called each step after the observation
        (which reads the joystick); the loop stops when it returns True.
        Returns "fell" if it stopped because the robot tipped over, "stopped"
        if should_stop stopped it.
        """
        if not self.ready:
            raise RuntimeError("Main process not ready")
        # Deadlines are fixed in advance (t0 + k*dt), so sleep overshoot on one
        # step shortens the next sleep instead of building up as drift.
        next_time = time.perf_counter()
        prev_start = next_time
        step = 0
        tilted_steps = 0
        while True:
            start_time = time.perf_counter()
            observation = self.get_observation()
            action = self.policy.predict(observation)
            # The sim feeds back the raw action, before scaling.
            self.last_action = action

            # Targets are the default pose (all zeros) + action_scale * action,
            # with the scale the model was trained with (its config.json).
            target = self.servo_hwi.clamp(self.policy.action_scale * action)
            if self.close_loop:
                self.servo_hwi.set_positions(target)
            if recorder is not None:
                recorder.add(start_time, observation, action, target, self.gravity,
                             self.accel, self.read_voltages())

            if should_stop is not None and should_stop():
                print(f"Stopped after {step * self.dt:.1f} s")
                return "stopped"

            if self.fall_tilt:
                tilted_steps = tilted_steps + 1 if self.tilt() > self.fall_tilt else 0
                if tilted_steps >= FALL_STEPS:
                    print(f"Fell: tilted {self.tilt():.0f} degrees after {step * self.dt:.1f} s")
                    return "fell"

            end_time = time.perf_counter()
            if self.verbose and step % PRINT_EVERY == 0:
                rate = 1 / (start_time - prev_start) if step else float("nan")
                print(
                    f"Action: {np.round(action, 3)}, step took"
                    f" {(end_time - start_time) * 1000:.1f} ms, rate {rate:.1f} Hz"
                )
            prev_start = start_time
            step += 1

            next_time += self.dt
            now = time.perf_counter()
            if next_time <= now:
                print(f"Control budget exceeded by {(now - next_time) * 1000:.1f} ms")
                # Resync: hold this late action for a full step, rather than
                # replacing it straight away to catch up.
                next_time = now + self.dt

            if channel is not None:
                channel.publish(observation.tolist())

            time.sleep(next_time - now)

    def stop(self):
        self.imu_loop.stop()
        self.servo_hwi.disable()
        self.ready = False