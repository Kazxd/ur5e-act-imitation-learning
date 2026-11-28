import warnings
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces
from scripts.scene import build_model, reset_to_home

CUBE_X = (0.42, 0.58)
CUBE_Y = (-0.10, 0.10)
LIFT_Z = 0.125        # cube centre height = 10 cm lift (cube is 5 cm tall)
HOLD_SECONDS = 1.0


class UR5eGraspEnv(gym.Env):
    metadata = {"render_fps": 30}

    def __init__(self, img_hw=(240, 320), fps=30, max_seconds=20):
        super().__init__()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.fps = fps
        self.substeps = round(1.0 / (fps * self.model.opt.timestep))
        self.max_steps = int(max_seconds * fps)
        self.hold_steps = int(HOLD_SECONDS * fps)
        self.h, self.w = img_hw
        self.renderer = mujoco.Renderer(self.model, self.h, self.w)
        self.cameras = ["front", "side"]
        self.cube_adr = self.model.jnt_qposadr[self.model.body("cube").jntadr[0]]

        lo = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        hi = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        self.action_space = spaces.Box(lo, hi, dtype=np.float32)
        self.observation_space = spaces.Dict({
            "pixels": spaces.Dict({
                c: spaces.Box(0, 255, (self.h, self.w, 3), np.uint8)
                for c in self.cameras}),
            "agent_pos": spaces.Box(-np.inf, np.inf, (7,), np.float32),
        })

    # ---- helpers ----
    def _obs(self):
        pixels = {}
        for c in self.cameras:
            self.renderer.update_scene(self.data, camera=c)
            pixels[c] = self.renderer.render().copy()
        state = np.concatenate([self.data.qpos[:6],
                                [self.data.ctrl[6] / 255.0]]).astype(np.float32)
        return {"pixels": pixels, "agent_pos": state}

    def cube_pos(self):
        return self.data.qpos[self.cube_adr:self.cube_adr + 3].copy()

    # ---- gym API ----
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        x = self.np_random.uniform(*CUBE_X)
        y = self.np_random.uniform(*CUBE_Y)
        reset_to_home(self.model, self.data, cube_xy=(x, y))
        self.t = 0
        self.hold = 0
        return self._obs(), {"cube_xy": (x, y)}

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self.data.ctrl[:] = action
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self.t += 1

        lifted = self.cube_pos()[2] > LIFT_Z
        self.hold = self.hold + 1 if lifted else 0
        success = self.hold >= self.hold_steps
        truncated = self.t >= self.max_steps
        return self._obs(), float(success), success, truncated, {"is_success": success}
