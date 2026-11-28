import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
import cv2
import numpy as np
import mujoco
import pygame
from scripts.env import UR5eGraspEnv

# ---- gamepad mapping (edit to match gamepad_test.py) ----
AX_X, AX_Y, AX_Z, AX_GRIP = 1, 0, 4, 5     # stick up = +x, stick right = -y (flip signs below if reversed)
SIGN_X, SIGN_Y, SIGN_Z = -1, -1, -1
BTN_RESET, BTN_QUIT = 0, 1
DEADZONE = 0.15
SPEED = 0.15                                # metres per second at full stick
FPS = 30
Z_MIN = 0.11                                # keeps the wrist from driving into the floor


class IK:
    """Damped least-squares IK for the 6 arm joints, holding a fixed orientation."""
    def __init__(self, model, damping=0.05):
        self.m, self.d, self.lam = model, mujoco.MjData(model), damping
        self.sid = model.site("attachment_site").id
        self.jp = np.zeros((3, model.nv)); self.jr = np.zeros((3, model.nv))

    def fk(self, q):
        self.d.qpos[:6] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def step(self, q, pos_t, rot_t):
        pos, rot = self.fk(q)
        mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
        J = np.vstack([self.jp[:, :6], self.jr[:, :6]])
        rot_err = 0.5 * sum(np.cross(rot[:, i], rot_t[:, i]) for i in range(3))
        e = np.concatenate([pos_t - pos, rot_err])
        dq = J.T @ np.linalg.solve(J @ J.T + self.lam**2 * np.eye(6), e)
        return q + dq


def stick(js, i):
    v = js.get_axis(i)
    return 0.0 if abs(v) < DEADZONE else v


_grip_state = [0.0]
def grip_cmd(js):
    """Trigger -> gripper command with deadzone and smoothing (kills analog jitter)."""
    t = (js.get_axis(AX_GRIP) + 1) / 2
    t = 0.0 if t < 0.05 else min(t, 1.0)
    _grip_state[0] += 0.3 * (t * 255 - _grip_state[0])
    return _grip_state[0]


def main():
    pygame.init(); pygame.joystick.init()
    js = pygame.joystick.Joystick(0); js.init()
    env = UR5eGraspEnv()
    ik = IK(env.model)
    clock = pygame.time.Clock()

    def reset():
        obs, info = env.reset()
        q = obs["agent_pos"][:6].astype(float)
        pos, rot = ik.fk(q)
        return obs, q, pos, rot

    obs, q_des, pos_t, rot_t = reset()
    grip = 0.0
    print("Left stick = x/y, right stick = height, right trigger = close gripper. A = reset, B = quit.")

    running = True
    while running:
        pygame.event.pump()
        for ev in pygame.event.get():
            if ev.type == pygame.JOYBUTTONDOWN:
                if ev.button == BTN_RESET:
                    obs, q_des, pos_t, rot_t = reset()
                if ev.button == BTN_QUIT:
                    running = False
            if ev.type == pygame.QUIT:
                running = False

        v = np.array([SIGN_X * stick(js, AX_X), SIGN_Y * stick(js, AX_Y), SIGN_Z * stick(js, AX_Z)])
        pos_t = pos_t + v * SPEED / FPS
        pos_t[2] = max(pos_t[2], Z_MIN)
        q_des = ik.step(q_des, pos_t, rot_t)
        grip = grip_cmd(js)

        action = np.concatenate([q_des, [grip]]).astype(np.float32)
        obs, r, term, trunc, info = env.step(action)

        img = np.hstack([obs["pixels"]["front"], obs["pixels"]["side"]])
        cv2.imshow("teleop", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)

        if term:
            print("SUCCESS: cube lifted and held for 1 s")
        if trunc:
            print("Time limit reached; resetting")
            obs, q_des, pos_t, rot_t = reset()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
