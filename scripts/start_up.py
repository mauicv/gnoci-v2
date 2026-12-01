"""Start and stop the policy from the controller's start button, without ssh.

Meant to run on the robot as a systemd service, from boot:

  listening  Waits for a controller (one with a start button and sticks) to
             connect, then for its start button.
  starting   Start pressed: the servos move to home, then hold it for
             START_DELAY seconds while you set the robot down.
  running    The policy runs, as `gnoci run --close-loop`.

Pressing start while starting or running stops the policy. A fall (the same
check as `gnoci run`), the controller disconnecting or an error stops it too.
Each time it stops, the servo torque goes off and it goes back to listening.

The settings below match `gnoci run`'s defaults, except that the loop is closed.

Run it by hand (stop with Ctrl-C):
  .venv/bin/python scripts/start_up.py

As a service, save this as /etc/systemd/system/gnoci-start-up.service, with
User, WorkingDirectory and ExecStart changed to where the repo is on the robot.
It runs .venv/bin/python directly, not `uv run`, which would sync the default
dependency groups and remove `control`:

  [Unit]
  Description=gnoci: run the policy from the controller's start button
  After=bluetooth.target

  [Service]
  User=pi
  WorkingDirectory=/home/pi/gnoci-v2
  ExecStart=/home/pi/gnoci-v2/.venv/bin/python -u scripts/start_up.py
  Restart=always
  RestartSec=5

  [Install]
  WantedBy=multi-user.target

then:
  sudo systemctl daemon-reload
  sudo systemctl enable --now gnoci-start-up
  journalctl -u gnoci-start-up -f     # Its output.
  sudo systemctl stop gnoci-start-up  # Before using `gnoci run` by hand.

Only one program can drive the servos and the IMU, so stop the service before
running `gnoci run` or the test commands.
"""

import signal
import sys
import time
import traceback

from evdev import InputDevice, ecodes, list_devices

from gnoci_v2.control.joystick_hwi import JoystickHWI
from gnoci_v2.control.main import Main

MODEL = "water-seeth-grape"
START_DELAY = 5.0  # Seconds holding home after the servos get there.
FALL_TILT = 60.0  # Degrees, for 0.1 s.
CLOSE_LOOP = True
VERBOSE = False

START_BUTTON = ecodes.BTN_START  # "Options" on a PS4 controller, "Start" on others.
POLL = 0.05  # Seconds between button checks while listening or counting down.


def find_controller():
  """The path of the first input device with a start button and sticks, or None.

  A PS controller also shows up as motion sensor and touchpad devices, which
  this skips.
  """
  for path in list_devices():
    try:
      caps = InputDevice(path).capabilities(absinfo=False)
    except OSError:
      continue
    if (START_BUTTON in caps.get(ecodes.EV_KEY, [])
        and {ecodes.ABS_X, ecodes.ABS_Y} <= set(caps.get(ecodes.EV_ABS, []))):
      return path
  return None


def wait_for_controller():
  print("Waiting for a controller...")
  while True:
    path = find_controller()
    if path is not None:
      try:
        joystick = JoystickHWI(path)
        print(f"Controller connected: {joystick.dev.name} ({path})")
        return joystick
      except (OSError, ValueError) as error:
        print(f"Can't use {path}: {error}")
    time.sleep(1.0)


def wait_for_start(joystick):
  """Returns True when start is pressed, False if the controller disconnects."""
  joystick.read()
  joystick.clear_presses()
  print("Listening: press start to run the policy")
  while True:
    joystick.read()
    if not joystick.connected:
      return False
    if joystick.take_press(START_BUTTON):
      return True
    time.sleep(POLL)


def countdown(joystick, seconds):
  """Holds home for seconds. Returns False if start is pressed or the controller goes."""
  end = time.monotonic() + seconds
  shown = None
  while (left := end - time.monotonic()) > 0:
    if shown != int(left + 0.999):
      shown = int(left + 0.999)
      print(f"Starting the policy in {shown} s (start to cancel)")
    joystick.read()
    if not joystick.connected or joystick.take_press(START_BUTTON):
      return False
    time.sleep(min(POLL, left))
  return True


def run_once(main, joystick):
  """Moves home, counts down and runs the policy until it stops. Torque off after."""
  try:
    main.init_main_process()  # Blocks until the servos reach home.
    joystick.read()
    joystick.clear_presses()  # Presses while moving home don't count.
    if not countdown(joystick, START_DELAY):
      print("Cancelled")
      return
    print("Policy started")
    result = main.start(
        should_stop=lambda: joystick.take_press(START_BUTTON) or not joystick.connected)
    print("Fell" if result == "fell" else "Stopped")
  except Exception:
    traceback.print_exc()
    print("Stopped by the error above")
  finally:
    try:
      main.stop()  # Torque off.
    except Exception:
      traceback.print_exc()
    if main.servo_hwi.read_retries:
      print(f"Servo reads tried again: {main.servo_hwi.read_retries}")
      main.servo_hwi.read_retries = 0


def main():
  # systemctl stop sends SIGTERM: exit through the finally blocks, so torque goes off.
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
  print(f"Model {MODEL}, close loop {CLOSE_LOOP}, start delay {START_DELAY} s,"
        f" fall tilt {FALL_TILT} degrees")
  robot = None
  try:
    while True:
      joystick = wait_for_controller()
      if robot is None:
        # Opens the servos and the IMU once; a wrong model name fails here.
        robot = Main(model_name=MODEL, close_loop=CLOSE_LOOP, verbose=VERBOSE,
                     fall_tilt=FALL_TILT, joystick_hwi=joystick)
        print(f"Loaded policy {robot.policy.name} (action_scale {robot.policy.action_scale})")
      else:
        robot.joystick_hwi = joystick
      while joystick.connected:
        if wait_for_start(joystick):
          run_once(robot, joystick)
      print("Controller disconnected")
  finally:
    if robot is not None and robot.ready:
      robot.stop()


if __name__ == "__main__":
  main()
