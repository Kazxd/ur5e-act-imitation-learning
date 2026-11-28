import numpy as np
import mujoco
from pathlib import Path

M = Path(__file__).resolve().parent.parent / "mujoco_menagerie"

# UR5e "ready" pose (radians): shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3
HOME_QPOS = np.array([2.88, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])


def build_model():
    arm = mujoco.MjSpec.from_file(str(M / "universal_robots_ur5e" / "ur5e.xml"))
    gripper = mujoco.MjSpec.from_file(str(M / "robotiq_2f85" / "2f85.xml"))
    arm.attach(gripper, site=arm.site("attachment_site"), prefix="gripper/")
    arm.option.impratio = 10
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.option.timestep = 1.0 / 600

    wb = arm.worldbody
    wb.add_light(pos=[0, 0, 2], dir=[0, 0, -1])
    wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05],
                rgba=[0.8, 0.75, 0.65, 1])

    cube = wb.add_body(name="cube", pos=[0.5, 0.0, 0.025])
    cube.add_freejoint()
    cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.025] * 3,
                  mass=0.05, friction=[1.5, 0.05, 0.001], rgba=[0.9, 0.1, 0.1, 1])

    wb.add_camera(name="front", pos=[1.0, 0, 0.7],
                  xyaxes=[0, 1, 0, -0.65, 0, 0.55])
    wb.add_camera(name="side", pos=[0.5, -0.9, 0.5],
                  xyaxes=[1, 0, 0, 0, 0.5, 0.85])
    return arm.compile()


def reset_to_home(model, data, cube_xy=(0.5, 0.0)):
    """Put the arm in its home pose and the cube at cube_xy."""
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = HOME_QPOS      # the first 6 joints are the arm
    data.ctrl[:6] = HOME_QPOS      # tell the position actuators to hold it
    # Find the cube's free joint and set where it sits (x, y, z, then orientation)
    adr = model.jnt_qposadr[model.body("cube").jntadr[0]]
    data.qpos[adr:adr + 7] = [cube_xy[0], cube_xy[1], 0.025, 1, 0, 0, 0]
    mujoco.mj_forward(model, data)
