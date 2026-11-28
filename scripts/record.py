import os
os.environ["SDL_VIDEODRIVER"] = "dummy"
import argparse
import shutil
from pathlib import Path
import numpy as np
import cv2
import pygame
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from env import UR5eGraspEnv
import teleop as T

REPO = "local/ur5e_grasp"
ROOT = Path(__file__).resolve().parent.parent / "datasets" / "ur5e_grasp"
TASK = "Pick up the red cube and lift it 10 cm"
STATE_NAMES = ["pan", "lift", "elbow", "wrist1", "wrist2", "wrist3", "gripper"]


def make_dataset(env, resume):
    if ROOT.exists():
        if resume:
            return LeRobotDataset.resume(REPO, root=ROOT)
        raise SystemExit(f"{ROOT} exists. Use --resume to add episodes, or --fresh to delete it.")
    h, w = env.h, env.w
    img = lambda: {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    features = {
        "observation.images.front": img(),
        "observation.images.side": img(),
        "observation.state": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (7,), "names": STATE_NAMES},
    }
    return LeRobotDataset.create(repo_id=REPO, fps=T.FPS, root=ROOT, robot_type="ur5e_sim",
                                 features=features, use_videos=True, image_writer_threads=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    if args.fresh and ROOT.exists():
        shutil.rmtree(ROOT)

    pygame.init(); pygame.joystick.init()
    js = pygame.joystick.Joystick(0); js.init()
    env = UR5eGraspEnv()
    ik = T.IK(env.model)
    ds = make_dataset(env, args.resume)
    import atexit, signal, sys
    closed = []
    def _close():
        if closed:
            return
        closed.append(1)
        try:
            ds.clear_episode_buffer()
            ds.finalize()
        except Exception as e:
            print("finalize failed:", e)
    atexit.register(_close)
    signal.signal(signal.SIGINT, lambda *a: sys.exit(0))
    clock = pygame.time.Clock()

    def reset():
        # wait for trigger release, so every episode starts with an open gripper
        T._grip_state[0] = 0.0
        warned = False
        while (js.get_axis(T.AX_GRIP) + 1) / 2 > 0.05:
            if not warned:
                print('Release the trigger to start the next episode')
                warned = True
            pygame.event.pump(); pygame.time.wait(20)
        obs, _ = env.reset()
        q = obs["agent_pos"][:6].astype(float)
        pos, rot = ik.fk(q)
        return obs, q, pos, rot

    obs, q_des, pos_t, rot_t = reset()
    saved = ds.num_episodes
    frames = 0
    msg = ""
    print("Auto-saves on success. A = discard & reset, B = finish & quit.")

    running = True
    while running:
        pygame.event.pump()
        discard = False
        for ev in pygame.event.get():
            if ev.type == pygame.JOYBUTTONDOWN:
                if ev.button == T.BTN_RESET:
                    discard = True
                if ev.button == T.BTN_QUIT:
                    running = False

        v = np.array([T.SIGN_X * T.stick(js, T.AX_X),
                      T.SIGN_Y * T.stick(js, T.AX_Y),
                      T.SIGN_Z * T.stick(js, T.AX_Z)])
        pos_t = pos_t + v * T.SPEED / T.FPS
        pos_t[2] = max(pos_t[2], T.Z_MIN)
        q_des = ik.step(q_des, pos_t, rot_t)
        grip = T.grip_cmd(js)
        action = np.concatenate([q_des, [grip]]).astype(np.float32)

        # record the observation we saw BEFORE acting, paired with the action we took
        ds.add_frame({
            "observation.images.front": obs["pixels"]["front"],
            "observation.images.side": obs["pixels"]["side"],
            "observation.state": obs["agent_pos"],
            "action": action,
            "task": TASK,
        })
        frames += 1
        obs, r, term, trunc, info = env.step(action)

        if term:
            ds.save_episode()
            saved += 1
            msg = f"saved episode {saved} ({frames} frames)"
            print(msg)
            obs, q_des, pos_t, rot_t = reset(); frames = 0
        elif trunc or discard:
            ds.clear_episode_buffer()
            msg = "discarded (timeout)" if trunc else "discarded"
            print(msg)
            obs, q_des, pos_t, rot_t = reset(); frames = 0

        img = np.hstack([obs["pixels"]["front"], obs["pixels"]["side"]]).copy()
        cv2.putText(img, f"saved: {saved}  frames: {frames}  {msg}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("record", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.waitKey(1)
        clock.tick(T.FPS)

    _close()
    print(f"Done. {saved} episodes in {ROOT}")


if __name__ == "__main__":
    main()
