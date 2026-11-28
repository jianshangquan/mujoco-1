# Unitree G1 in MuJoCo

Standing policy for the Unitree G1 29-DoF model. The trainer lives in `stand/`. The robot model is `models/g1/scene_29dof.xml`, from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), under the BSD 3-Clause license in `models/g1/LICENSE`.

The policy picks a target angle for each of the 29 joints. `stand/train_g1.py` turns those targets into torque and writes the motor commands. Training prints to the terminal. The viewer is a separate window. Checkpoints are saved as `stand/g1_stand.pt`.

```bash
make train   # learn a standing policy, saves stand/g1_stand.pt
make resume  # continue training from stand/g1_stand.pt
make watch   # load stand/g1_stand.pt and run it in the MuJoCo viewer
make play    # same playback, explicit checkpoint path
```

Walking is a separate trainer in `walk/`. A clock steps the legs, and the policy learns to keep that step at 0.5 m/s. It saves `walk/g1_walk.pt`. `speed` in the log is the average forward velocity in meters per second. The target is 0.50.

```bash
make walk         # learn a walking policy
make walk-resume  # continue from walk/g1_walk.pt
make walk-watch   # play walk/g1_walk.pt in the viewer
make walk-play    # same playback
```

On macOS the viewer has to be started with `mjpython`. Every command above uses it. During training, the weights are written every 10 updates. The viewer opens for one episode every 100 updates, then training continues.
