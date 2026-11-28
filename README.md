# Imitation Learning for a Simulated UR5e: Gamepad Teleoperation to ACT Policy

An end-to-end imitation learning pipeline in PyTorch using [LeRobot](https://github.com/huggingface/lerobot)
and MuJoCo. A simulated 6-DoF UR5e arm with a Robotiq 2F-85 gripper is teleoperated with a gamepad to
collect demonstrations, and an Action Chunking Transformer (ACT) policy is trained to grasp and lift a cube
autonomously.

**Result: 95/100 successful autonomous grasps (95.0%, 95% CI about 91% to 99%) on held-out random seeds.**

### ACT policy rollout

The trained ACT policy controlling the UR5e robot:

![ACT policy applied to the UR5e robot](demo.gif)

## Pipeline

```
 MuJoCo scene (scripts/scene.py)  ->  Gymnasium env (scripts/env.py)  ->  gamepad teleop + IK (scripts/teleop.py)
                                      |                              |
                                      v                              v
                           autonomous eval (scripts/eval.py)      recorder (scripts/record.py)
                                      ^                              |
                                      |                              v
                        trained ACT policy  <-  lerobot-train  <-  LeRobotDataset (64 episodes)
```

| Phase | File | What it does |
|---|---|---|
| 1. Simulation | `scripts/scene.py`, `scripts/env.py` | UR5e + 2F-85, floor as table, 5 cm cube with randomized position, two cameras. Gymnasium env at 30 Hz. |
| 2. Teleoperation | `scripts/teleop.py` | Gamepad sticks drive end-effector x/y/z, trigger drives the gripper. Damped least-squares IK holds the gripper pointing down. |
| 3. Demonstrations | `scripts/record.py` | Records both camera streams, joint state and actions into the LeRobotDataset format. Auto-saves on success. |
| 4. Training | `lerobot-train` | ACT, chunk size 50, 30k steps. |
| 5. Evaluation | `scripts/eval.py` | Runs the policy autonomously, counts successes, saves failure videos. |
| 6. Demo | `scripts/make_demo.py` | Renders a highlight video of successful policy rollouts. |


### Joystick gamepad control

UR5e arm controlled with a joystick gamepad:

![Joystick-controlled UR5e arm](joystickControl.gif)

## Task definition

- **Observation:** two RGB cameras (240x320, `front` and `side`) plus a 7-dim state (6 joint angles and the
  gripper command scaled to 0-1).
- **Action (7-dim):** 6 absolute joint position targets plus the gripper command (0-255).
- **Cube placement:** x in [0.42, 0.58] m, y in [-0.10, 0.10] m, randomized each episode.
- **Success:** cube center above 0.125 m (a 10 cm lift of the 5 cm cube) for 30 consecutive control steps (1 s).
- **Time limit:** 20 s per episode.

The success definition was fixed before any evaluation.

## Results

| Evaluation | Seeds | Setting | Successes |
|---|---|---|---|
| **Held-out (headline)** | 5000-5099 | `n_action_steps=50` | **95/100 = 95.0%** (CI about 91% to 99%) |
| Tuning set | 1000-1099 | `n_action_steps=50` | 94/100 |
| Tuning set | 1000-1099 | `n_action_steps=20` | 80/100 |
| Tuning set | 1000-1099 | `n_action_steps=10` | 42/100 |

The setting for the held-out run was chosen on the tuning seeds before the held-out run, so the headline number
is not the best of several tries on the same seeds.

**Replanning more often hurt.** My hypothesis (untested) is that consecutive action chunks are predicted
independently and disagree slightly where they meet, so frequent replanning produces hesitation. The ACT paper's
temporal ensembling, which averages overlapping chunks, is the natural next experiment.

**Training:** 30,000 steps, batch size 8, about 23 epochs over 10,453 frames, 1h15m on an RTX 4050 (6 GB,
about 1.3 GB used). Final `l1_loss` about 0.087. `kld_loss` ended near 0.001, meaning the CVAE latent carries
almost no information, consistent with consistent, low-variance demonstrations.

**Failure analysis:** Some failures are observed to be caused by poor gripping position which either completely misses the box or swipes past it. In most failure scenarios, the robot does not begin descend at all and instead stays in its home position, swaying slightly.

## Limitations

- Simulation only. No sim-to-real claim.
- One object (a cube), one task, gripper orientation fixed pointing down.
- 64 demonstrations from a single operator, with identical physics at train and test time.
- Cube position randomized within a 16 cm x 20 cm region only; behavior outside it is untested.
- Success rate has sampling uncertainty: with 100 trials the 95% interval is about +/-4 points.
- `scripts/make_demo.py` shows successful rollouts only. It is a highlight reel, not the success rate.

## Hardware

- Gamepad: Xbox 360 wired controller (Linux `xpad` axis layout: left stick axes 0/1, right stick vertical
  axis 4, right trigger axis 5, A = button 0, B = button 1). Edit the constants at the top of `scripts/teleop.py` for
  other pads.
- GPU: NVIDIA RTX 4050 Laptop, 6 GB. Training and evaluation both fit comfortably.
- OS: Linux (Ubuntu), Python 3.12.

## Setup


```bash
conda create -y -n lerobot python=3.12
conda activate lerobot
conda install -y ffmpeg -c conda-forge

git clone https://github.com/huggingface/lerobot.git
cd lerobot && pip install -e ".[dataset,training]" && cd ..

pip install -r requirements.txt
git clone https://github.com/google-deepmind/mujoco_menagerie.git
```

If conda complains about Terms of Service, run `conda tos accept` for the channels it lists.
The versions I used are in `requirements.txt`. LeRobot changes quickly; flags below match `0.7.1` (tested on commit `e5be0c16`).

## Reproduce

**1. Check the scene and environment**

```bash
python scripts/test_env.py
```

**2. Practice teleoperation**

```bash
python scripts/teleop.py
```

Left stick moves x/y, right stick moves height, right trigger closes the gripper, A resets, B quits.

**3. Record demonstrations** (quit with **B**, never Ctrl+C, so the dataset is finalized)

```bash
python scripts/record.py --fresh      # first session, deletes any existing dataset
python scripts/record.py --resume     # later sessions append
```

Episodes auto-save on success. A discards the current attempt. Record in batches of 10 to 15 and verify the
dataset loads after each batch.

**4. Train**

```bash
lerobot-train \
  --dataset.repo_id=local/ur5e_grasp --dataset.root=datasets/ur5e_grasp \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=50 --policy.n_action_steps=50 \
  --batch_size=8 --steps=30000 --log_freq=200 --save_freq=5000 \
  --output_dir=outputs/act_ur5e --job_name=act_ur5e
```

**5. Evaluate**

```bash
python scripts/eval.py --ckpt outputs/act_ur5e/checkpoints/last/pretrained_model \
  --episodes 100 --n_action_steps 50 --seed0 5000 --videos eval_videos_heldout
```

**6. Render a demo video**

```bash
python scripts/make_demo.py --ckpt outputs/act_ur5e/checkpoints/last/pretrained_model --n 5
```

## Pretrained weights and data

- Policy: https://huggingface.co/Kazxd/act-ur5e-grasp
- Demonstrations: https://huggingface.co/datasets/Kazxd/ur5e-grasp-demos

Evaluate without training anything:

    hf download Kazxd/act-ur5e-grasp --local-dir model
    python scripts/eval.py --ckpt model --episodes 100 --n_action_steps 50 --seed0 5000


## Lessons learned

- Interrupting the recorder with Ctrl+C left Parquet files without footers and cost an entire recording session.
  `scripts/record.py` now finalizes on exit, and I verify the dataset loads after every session.
- A trigger-smoothing filter that persisted across episodes made some demos start with a half-closed gripper.
  The recorder now waits for the trigger to be released before each episode.
- The physics timestep must divide the control period evenly (1/600 s gives exactly 20 substeps per 30 Hz step),
  otherwise video timestamps and control timing drift.

## References

- Zhao, Kumar, Levine, Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT / ALOHA),
  RSS 2023. arXiv:2304.13705
- [LeRobot](https://github.com/huggingface/lerobot), [MuJoCo](https://mujoco.org),
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (UR5e and Robotiq 2F-85 models)

## License

This project is licensed under the [MIT License](LICENSE).
