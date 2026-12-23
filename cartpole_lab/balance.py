import math
import mujoco
from controller import control

model = mujoco.MjModel.from_xml_path("cartpole.xml")
data = mujoco.MjData(model)
dt = model.opt.timestep
data.joint("hinge").qpos[0] = math.radians(5)
mujoco.mj_forward(model, data)
area = 0.0

for step in range(round(1.0 / dt)):
    theta = data.joint("hinge").qpos[0]
    omega = data.joint("hinge").qvel[0]
    force, area = control(theta, omega, area, dt,
                          kp=50, ki=0, kd=9, limit=20)
    data.actuator("push").ctrl[0] = force
    mujoco.mj_step(model, data)

angle_deg = math.degrees(data.joint("hinge").qpos[0])
position = data.joint("slide").qpos[0]
print(f"{data.time:.1f} s: {angle_deg:.3f} deg, {position:.3f} m")
