"""Run the exported Reachy tracking PPO locally. Preview is the default."""
import argparse
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent


def predict(weights, obs):
    x = np.clip(np.asarray(obs, np.float32), -2, 2)
    for i in (0, 1):
        x = np.tanh(x @ weights[f"w{i}"].T + weights[f"b{i}"])
    return np.clip(x @ weights["w2"].T + weights["b2"], -1, 1)


def run(args):
    import cv2
    from reachy_mini import ReachyMini
    from scipy.spatial.transform import Rotation

    with np.load(ROOT / "actor.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    detector = cv2.FaceDetectorYN.create(str(ROOT / "yunet.onnx"), "", (320, 192), 0.8)
    frames = single = slow = sent = 0
    with ReachyMini(connection_mode="localhost_only", automatic_body_yaw=False) as robot:
        robot.stop_head_tracking()
        if args.move:
            status = robot.client.get_status()
            mode = status.backend_status.motor_control_mode
            if str(getattr(mode, "value", mode)).lower() != "enabled":
                raise SystemExit("Wake Reachy and enable its motors in Control, then retry.")
        initial = robot.get_current_head_pose().copy()
        roll, pitch, yaw = Rotation.from_matrix(initial[:3, :3]).as_euler("xyz")
        body = robot.get_current_joint_positions()[0][0]
        start = np.array([yaw, pitch, body])
        limits = weights["limits"]
        if not np.isfinite(start).all() or np.any(np.abs(start) >= limits):
            raise SystemExit("Start with Reachy awake and looking straight ahead.")
        command = start.copy()
        prev = np.zeros(3)
        max_travel = np.deg2rad([8., 6., 5.])
        low, high = np.maximum(-limits, start-max_travel), np.minimum(limits, start+max_travel)
        old_frame = None
        last_change = last_log = begin = time.monotonic()
        pending = True
        while time.monotonic() - begin < args.seconds:
            tick = time.monotonic()
            frame = robot.media.get_frame()
            if frame is None:
                if tick - last_change > 3:
                    raise SystemExit("Camera returned no frames. Check the camera preview in Control.")
                time.sleep(.04)
                continue
            small = cv2.resize(frame, (320, 192), interpolation=cv2.INTER_AREA)
            if not np.array_equal(small, old_frame):
                last_change = tick
                old_frame = small
            if tick - last_change > .5:
                raise SystemExit("Camera image stopped updating.")
            _, boxes = detector.detect(small)
            faces = [] if boxes is None else boxes[:, :4]
            frames += 1
            measured_pose = robot.get_current_head_pose()
            angles = Rotation.from_matrix(measured_pose[:3, :3]).as_euler("xyz")
            measured = np.array([angles[2], angles[1], robot.get_current_joint_positions()[0][0]])
            if not np.isfinite(measured).all():
                raise SystemExit("Invalid robot pose.")
            if args.move and np.max(np.abs(command - measured)) > np.deg2rad(8):
                raise SystemExit("Measured pose diverged from commanded pose.")
            if len(faces) == 1:
                single += 1
                x, y, w, h = faces[0]
                error = np.array([(2*x+w)/320-1, (2*y+h)/192-1])
                if pending or not args.move:
                    command = measured.copy()
                obs = np.r_[error, 1., command/limits, measured/limits, prev]
                action = predict(weights, obs)
                if not np.isfinite(action).all():
                    raise SystemExit("Invalid policy output.")
                now = time.monotonic()
                slow += int(now - tick >= .15)
                if now - last_log >= .4:
                    print("face xy", error.round(2), "PPO yaw/pitch/body", action.round(2), flush=True)
                    last_log = now
                if args.move and now - tick < .15 and now - begin < args.seconds:
                    # Scale the trained rates down for a supervised first hardware run.
                    delta = action * weights["speed"] * .1 * weights["dt"]
                    command = np.clip(command + delta, low, high)
                    target = initial.copy()
                    target[:3,:3] = Rotation.from_euler("xyz", [roll, command[1], command[0]]).as_matrix()
                    robot.set_target(head=target, body_yaw=float(command[2]))
                    sent += 1
                    prev = action
                pending = False
            else:
                if tick-last_log >= 1:
                    print("Waiting for exactly one face; found", len(faces), flush=True)
                    last_log = tick
                prev = np.zeros(3)
                pending = True
            time.sleep(max(0, float(weights["dt"]) - (time.monotonic() - tick)))

        print(f"Summary: one_face={single}/{frames} slow_face_frames={slow} motion_commands={sent}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--move", action="store_true")
    parser.add_argument("--seconds", type=int, choices=range(1, 301), metavar="1..300", default=15)
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        print("Stopped.")
