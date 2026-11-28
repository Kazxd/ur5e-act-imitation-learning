import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse, json
from pathlib import Path
import numpy as np
import torch
import cv2
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from scripts.env import UR5eGraspEnv

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="path to .../checkpoints/XXXXXX/pretrained_model")
ap.add_argument("--episodes", type=int, default=100)
ap.add_argument("--n_action_steps", type=int, default=None, help="replan every N steps (<= chunk_size)")
ap.add_argument("--seed0", type=int, default=1000)
ap.add_argument("--videos", default="eval_videos")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
policy = ACTPolicy.from_pretrained(args.ckpt)
if args.n_action_steps:
    policy.config.n_action_steps = args.n_action_steps
policy.to(device).eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=args.ckpt)
print(f"chunk_size={policy.config.chunk_size}  n_action_steps={policy.config.n_action_steps}")

env = UR5eGraspEnv()
Path(args.videos).mkdir(exist_ok=True)
results = []

def to_batch(obs):
    f = lambda im: torch.from_numpy(im).permute(2, 0, 1).float() / 255.0   # HWC uint8 -> CHW [0,1]
    return {
        "observation.images.front": f(obs["pixels"]["front"]),
        "observation.images.side": f(obs["pixels"]["side"]),
        "observation.state": torch.from_numpy(obs["agent_pos"]).float(),
    }

for ep in range(args.episodes):
    obs, info = env.reset(seed=args.seed0 + ep)
    policy.reset()
    frames, success, steps = [], False, 0
    while True:
        with torch.inference_mode():
            action = post(policy.select_action(pre(to_batch(obs))))
        action = action.squeeze(0).cpu().numpy() if hasattr(action, "cpu") else np.asarray(action).squeeze()
        obs, r, term, trunc, step_info = env.step(action)
        frames.append(np.hstack([obs["pixels"]["front"], obs["pixels"]["side"]]))
        steps += 1
        if step_info["is_success"]:
            success = True
        if term or trunc:
            break
    results.append(success)
    print(f"ep {ep:3d}  cube_xy=({info['cube_xy'][0]:.2f},{info['cube_xy'][1]:.2f})  "
          f"{'SUCCESS' if success else 'fail   '}  steps={steps}  running={np.mean(results):.0%}")
    if not success:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(f"{args.videos}/fail_{ep:03d}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for fr in frames:
            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        vw.release()

n, k = len(results), int(sum(results))
p = k / n
se = (p * (1 - p) / n) ** 0.5
print(f"\nRESULT: {k}/{n} successes = {p:.1%}  (95% CI about {max(0,p-1.96*se):.0%} to {min(1,p+1.96*se):.0%})")
json.dump({"ckpt": args.ckpt, "n_action_steps": policy.config.n_action_steps,
           "successes": k, "episodes": n}, open(f"{args.videos}/result.json", "w"))
