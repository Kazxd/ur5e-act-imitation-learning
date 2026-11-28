import cv2
import numpy as np
from env import UR5eGraspEnv

env = UR5eGraspEnv()
print("physics substeps per control step:", env.substeps)

obs, info = env.reset(seed=0)
print("cube start:", info["cube_xy"])
print("agent_pos:", np.round(obs["agent_pos"], 2))
for c, img in obs["pixels"].items():
    print(c, img.shape, img.dtype)
    cv2.imwrite(f"cam_{c}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

home = obs["agent_pos"].copy()
action = np.concatenate([home[:6], [0.0]])
for _ in range(60):                       # hold still for 2 s
    obs, r, term, trunc, info = env.step(action)
print("cube z after 2 s idle:", round(env.cube_pos()[2], 3), "(should stay ~0.025)")
print("success flag:", info["is_success"], "(should be False)")
