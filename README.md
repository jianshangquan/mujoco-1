# Unitree G1 in MuJoCo

Standing policy for the Unitree G1 29-DoF model in `models/g1/scene_29dof.xml`. The model is Unitree's, from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), under the BSD 3-Clause license in `models/g1/LICENSE`.

The policy picks a target angle for each of the 29 joints. `train_g1.py` turns those targets into torque and writes the motor commands. Training prints to the terminal. The viewer is a separate window.

```bash
make train   # learn a standing policy, saves g1_stand.pt
make watch   # open the G1 in the MuJoCo viewer
make play    # play g1_stand.pt in the viewer
```

On macOS the viewer has to be started with `mjpython`. `make watch` and `make play` do that. `make train` uses `python3`.
