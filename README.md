# Unitree G1 in MuJoCo

Standing policy for the Unitree G1 29-DoF model in `models/g1/scene_29dof.xml`. The model is Unitree's, from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), under the BSD 3-Clause license in `models/g1/LICENSE`.

The policy picks a target angle for each of the 29 joints. `train_g1.py` turns those targets into torque and writes the motor commands. Training prints to the terminal. The viewer is a separate window.

```bash
make train   # learn a standing policy, saves g1_stand.pt
make resume  # continue training from g1_stand.pt
make watch   # load g1_stand.pt and run it in the MuJoCo viewer
make play    # same playback, explicit checkpoint path
```

On macOS the viewer has to be started with `mjpython`. Every command above uses it. During `make train`, the weights are written to `g1_stand.pt` every 10 updates. The viewer opens for one episode every 100 updates, then training continues.
