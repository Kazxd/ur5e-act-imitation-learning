"""Render a demo video of the trained ACT policy.

Runs the policy on consecutive seeds and keeps only successful episodes, stitched into one mp4
(front + side camera, upscaled, with a caption). Failures are skipped, so say so in the README:
this is a highlight reel, NOT the success rate. The success rate comes from eval.py.

Usage:
  python make_demo.py --ckpt outputs/act_ur5e/checkpoints/last/pretrained_model --n 5
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import numpy as np
import torch
import cv2
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from scripts.env import UR5eGraspEnv

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--n", type=int, default=5, help="number of successful episodes to include")
ap.add_argument("--n_action_steps", type=int, default=50)
ap.add_argument("--seed0", type=int, default=7000)
ap.add_argument("--max_tries", type=int, default=30)
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--out", default="demo.mp4")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
policy = ACTPolicy.from_pretrained(args.ckpt)
policy.config.n_action_steps = args.n_action_steps
policy.to(device).eval()
pre, post = make_pre_post_processors(policy.config, pretrained_path=args.ckpt)

env = UR5eGraspEnv()


def to_batch(obs):
    f = lambda im: torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
    return {
        "observation.images.front": f(obs["pixels"]["front"]),
        "observation.images.side": f(obs["pixels"]["side"]),
        "observation.state": torch.from_numpy(obs["agent_pos"]).float(),
    }


def caption(frame, text):
    frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_LINEAR)
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


writer, kept, tries = None, 0, 0
while kept < args.n and tries < args.max_tries:
    seed = args.seed0 + tries
    tries += 1
    obs, info = env.reset(seed=seed)
    policy.reset()
    frames, success = [], False
    while True:
        with torch.inference_mode():
            action = post(policy.select_action(pre(to_batch(obs))))
        action = action.squeeze(0).cpu().numpy() if hasattr(action, "cpu") else np.asarray(action).squeeze()
        obs, r, term, trunc, step_info = env.step(action)
        frames.append(np.hstack([obs["pixels"]["front"], obs["pixels"]["side"]]))
        success = success or step_info["is_success"]
        if term or trunc:
            break
    print(f"seed {seed}: {'success' if success else 'fail (skipped)'}")
    if not success:
        continue
    kept += 1
    frames = [caption(f.copy(), f"ACT policy | episode {kept}/{args.n} | autonomous") for f in frames]
    frames += [frames[-1]] * 30                       # hold the last frame for 1 s
    if writer is None:
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))

if writer is not None:
    writer.release()
print(f"Wrote {args.out}: {kept} successful episodes out of {tries} tries "
      f"(a highlight reel; see eval.py for the real success rate)")
