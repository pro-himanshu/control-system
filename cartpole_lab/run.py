"""Run a cart-pole experiment and save a CSV and a plot."""
import argparse
import csv
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from controller import control

MODES = {"off": (0, 0, 0), "p": (50, 0, 0),
         "pd": (50, 0, 9), "pid": (50, 25, 9)}
COLUMNS = ("time_s", "angle_deg", "rate_rad_s", "cart_m", "cart_m_s",
           "motor_N", "bias_N", "area_rad_s")


def simulate(model, angle, bias, duration, gains):
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    data.joint("hinge").qpos[0] = math.radians(angle)
    mujoco.mj_forward(model, data)
    area = 0.0
    records = []
    limit = model.actuator("push").ctrlrange[1]
    steps = round(duration / dt)
    force = 0.0
    for step in range(steps + 1):
        theta = data.joint("hinge").qpos[0]
        omega = data.joint("hinge").qvel[0]
        # Record the final state without integrating an extra interval.
        if step < steps:
            force, area = control(theta, omega, area, dt, *gains, limit)
        disturbance = bias if step * dt >= 1.0 else 0.0
        records.append((data.time, math.degrees(theta), omega,
                        data.joint("slide").qpos[0], data.joint("slide").qvel[0],
                        force, disturbance, area))
        if step < steps:
            data.actuator("push").ctrl[0] = force
            data.qfrc_applied[model.joint("slide").dofadr[0]] = disturbance
            mujoco.mj_step(model, data)
    return np.array(records)


def write_results(log, mode):
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    with (folder / f"{mode}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows(log)
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    for ax, col, label in zip(axes, (1, 3, 5),
                             ("Pole angle (deg)", "Cart position (m)", "Force (N)")):
        ax.plot(log[:, 0], log[:, col], label="Motor" if col == 5 else mode)
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[2].plot(log[:, 0], log[:, 6], "--", label="External bias")
    axes[2].legend()
    axes[2].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(folder / f"{mode}.png", dpi=150)
    plt.close(fig)
    print(f"At {log[-1,0]:.2f} s: angle = {log[-1,1]:.3f} deg, "
          f"cart = {log[-1,3]:.3f} m, motor = {log[-1,5]:.3f} N")
    print(f"Saved {folder / (mode + '.csv')} and {folder / (mode + '.png')}")


def replay(model, log):
    import mujoco.viewer
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        start = time.monotonic()
        for row in log[::10]:
            if not viewer.is_running():
                break
            time.sleep(max(0.0, start + row[0] - time.monotonic()))
            with viewer.lock():
                data.joint("slide").qpos[0] = row[3]
                data.joint("hinge").qpos[0] = math.radians(row[1])
                data.time = row[0]
                viewer.cam.lookat[:] = (row[3], 0, .42)
                viewer.cam.azimuth = 90
                viewer.cam.elevation = -12
                viewer.cam.distance = 2
                mujoco.mj_forward(model, data)
            viewer.sync()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="pd")
    parser.add_argument("--angle", type=float, default=5.0, help="Initial angle (degrees)")
    parser.add_argument("--bias", type=float, default=0.0, help="Cart force from 1 s (N)")
    parser.add_argument("--duration", type=float, default=8.0, help="Seconds")
    for gain in ("kp", "ki", "kd"):
        parser.add_argument("--" + gain, type=float, help="Override the preset gain")
    parser.add_argument("--view", action="store_true", help="Replay in the desktop viewer")
    args = parser.parse_args()
    if args.duration < 0.002:
        parser.error("Choose a duration of at least 0.002 seconds")
    gains = tuple(preset if value is None else value for preset, value in
                  zip(MODES[args.mode], (args.kp, args.ki, args.kd)))
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("cartpole.xml")))
    log = simulate(model, args.angle, args.bias, args.duration, gains)
    write_results(log, args.mode)
    if args.view:
        replay(model, log)


if __name__ == "__main__":
    main()
