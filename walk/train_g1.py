"""Train a Unitree G1 walking policy in MuJoCo.

The scene is models/g1/scene_29dof.xml. A clock steps the legs around a crouch,
and the policy adds a joint-position correction. This file turns the sum into
torque with a PD law. The target is 0.5 m/s forward.

    python3 walk/train_g1.py
    mjpython walk/train_g1.py --watch
    mjpython walk/train_g1.py --play walk/g1_walk.pt

On macOS the viewer has to be started with mjpython, not python3.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
XML = ROOT.parent / "models" / "g1" / "scene_29dof.xml"

# Slight crouch. Joint order matches g1_29dof.xml:
# left leg, right leg, waist, left arm, right arm.
Q_STAND = np.array(
    [
        -0.15, 0.0, 0.0, 0.35, -0.20, 0.0,
        -0.15, 0.0, 0.0, 0.35, -0.20, 0.0,
        0.0, 0.0, 0.0,
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)

KP = np.array(
    [
        300, 300, 300, 450, 240, 240,
        300, 300, 300, 450, 240, 240,
        200, 40, 40,
        40, 40, 40, 40, 20, 5, 5,
        40, 40, 40, 40, 20, 5, 5,
    ],
    dtype=np.float64,
)
KD = np.array(
    [
        8, 8, 8, 16, 12, 12,
        8, 8, 8, 16, 12, 12,
        5, 2, 2,
        1, 1, 1, 1, 0.5, 0.2, 0.2,
        1, 1, 1, 1, 0.5, 0.2, 0.2,
    ],
    dtype=np.float64,
)

ACTION_SCALE = 0.2
CONTROL_DT = 0.02
PHYSICS_DT = 0.002
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))
MAX_EPISODE_STEPS = 1000  # 20 seconds
COMMAND_SPEED = 0.5  # m/s, world +x
GAIT_PERIOD = 1.2  # seconds, one left-right cycle


def _running_stats_update(mean, var, count, batch):
    batch_mean = batch.mean(axis=0)
    batch_var = batch.var(axis=0)
    batch_count = batch.shape[0]
    delta = batch_mean - mean
    total = count + batch_count
    new_mean = mean + delta * batch_count / total
    m_a = var * count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + delta**2 * count * batch_count / total
    return new_mean, m2 / total, total


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ELU(),
            nn.Linear(256, 256),
            nn.ELU(),
        )
        self.mu = nn.Linear(256, act_dim)
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        self.value = nn.Linear(256, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.0))

    def forward(self, obs: torch.Tensor):
        hidden = self.backbone(obs)
        return self.mu(hidden), self.value(hidden).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        mean, value = self.forward(obs)
        std = self.log_std.clamp(-2.5, -1.5).exp()
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value


class G1WalkEnv:
    """One G1 in scene_29dof.xml. Action is a 29-vector in [-1, 1]."""

    def __init__(self, xml_path: Path = XML, seed: int = 0):
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = PHYSICS_DT
        self.m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.rng = np.random.default_rng(seed)

        self.nu = self.m.nu
        if self.nu != Q_STAND.shape[0]:
            raise RuntimeError(f"expected 29 actuators, model has {self.nu}")

        self.pelvis_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.limits = self.m.actuator_ctrlrange.copy()
        hinge = np.arange(self.m.njnt)[self.m.jnt_type != mujoco.mjtJoint.mjJNT_FREE]
        self.q_low = self.m.jnt_range[hinge, 0].copy()
        self.q_high = self.m.jnt_range[hinge, 1].copy()
        self.q_stand = np.clip(Q_STAND, self.q_low, self.q_high)
        self.foot_geom_ids = self._foot_soles()

        # gravity, gyro, linear, joints, joint vel, last action, command, phase
        self.obs_dim = 3 + 3 + 3 + self.nu + self.nu + self.nu + 1 + 2
        self.act_dim = self.nu
        self.last_action = np.zeros(self.nu, dtype=np.float64)
        self.step_count = 0
        self.stand_height = 0.75
        self.command = COMMAND_SPEED

    def _foot_soles(self):
        ids = []
        for name in ("left_sole", "right_sole"):
            geom_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                raise RuntimeError(f"foot sole {name} was not found")
            ids.append(geom_id)
        return np.array(ids, dtype=int)

    def _feet_contact(self):
        planted = np.zeros(len(self.foot_geom_ids), dtype=bool)
        for i in range(self.d.ncon):
            contact = self.d.contact[i]
            for k, geom in enumerate(self.foot_geom_ids):
                if contact.geom1 == geom or contact.geom2 == geom:
                    planted[k] = True
        return planted

    def _plant_feet(self):
        self.d.qpos[2] = 0.85
        mujoco.mj_forward(self.m, self.d)
        bottoms = []
        for geom_id in self.foot_geom_ids:
            bottoms.append(self.d.geom_xpos[geom_id, 2] - self.m.geom_size[geom_id, 2])
        self.d.qpos[2] -= min(bottoms) - 0.002
        mujoco.mj_forward(self.m, self.d)
        self.stand_height = float(self.d.qpos[2])

    def _phase(self):
        cycle = (self.step_count * CONTROL_DT) % GAIT_PERIOD
        angle = 2.0 * np.pi * cycle / GAIT_PERIOD
        return float(np.sin(angle)), float(np.cos(angle))

    def _gait_offset(self):
        """Swing the thigh forward. The knee bends only enough to clear the ground."""
        sine, _ = self._phase()
        left = max(sine, 0.0)
        right = max(-sine, 0.0)
        lift_l = float(np.sin(np.pi * left))
        lift_r = float(np.sin(np.pi * right))
        offset = np.zeros(self.nu, dtype=np.float64)
        hip, knee, ankle, stance = 0.35, 0.25, 0.15, 0.15
        offset[0] = -hip * left + stance * right
        offset[3] = knee * lift_l
        offset[4] = -ankle * lift_l
        offset[6] = -hip * right + stance * left
        offset[9] = knee * lift_r
        offset[10] = -ankle * lift_r
        return offset, sine

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        noise = self.rng.uniform(-0.02, 0.02, size=self.nu)
        self.d.qpos[7:] = np.clip(self.q_stand + noise, self.q_low, self.q_high)
        self.d.qpos[3] = 1.0
        self._plant_feet()
        self.d.qvel[6:] = self.rng.uniform(-0.05, 0.05, size=self.nu)
        self.last_action[:] = 0.0
        self.step_count = 0
        mujoco.mj_forward(self.m, self.d)
        return self.observation()

    def observation(self):
        rotation = self.d.xmat[self.pelvis_id].reshape(3, 3)
        gravity = rotation.T @ np.array([0.0, 0.0, -1.0])
        spatial = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.pelvis_id, spatial, 1)
        gyro = spatial[:3]
        linear = spatial[3:]
        q = self.d.qpos[7:]
        qd = self.d.qvel[6:]
        phase = self._phase()
        obs = np.concatenate(
            [gravity, gyro, linear, q - self.q_stand, qd, self.last_action, [self.command], phase]
        )
        return obs.astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        gait_offset, sine = self._gait_offset()
        target = np.clip(self.q_stand + gait_offset + action * ACTION_SCALE, self.q_low, self.q_high)
        torque_penalty = 0.0
        for _ in range(SUBSTEPS):
            torque = KP * (target - self.d.qpos[7:]) - KD * self.d.qvel[6:]
            torque = np.clip(torque, self.limits[:, 0], self.limits[:, 1])
            self.d.ctrl[:] = torque
            torque_penalty += float(np.dot(torque, torque))
            mujoco.mj_step(self.m, self.d)
        torque_penalty /= SUBSTEPS

        self.step_count += 1
        obs = self.observation()
        gravity_z = float(obs[2])
        height = float(self.d.qpos[2])
        upright = -gravity_z
        height_score = float(np.exp(-((height - self.stand_height) ** 2) / 0.08))
        forward = float(self.d.qvel[0])
        lateral = float(self.d.qvel[1])
        yaw_rate = float(self.d.qvel[5])
        track = float(np.exp(-((forward - self.command) ** 2) / 0.25))
        feet = self._feet_contact()
        stepping = float(feet[0] != feet[1])
        foot_z = [self.d.geom_xpos[geom, 2] for geom in self.foot_geom_ids]
        swing = foot_z[0] * max(sine, 0.0) + foot_z[1] * max(-sine, 0.0)
        clear = float(np.clip((swing - 0.012) / 0.04, 0.0, 1.0))
        action_rate = float(np.dot(action - self.last_action, action - self.last_action))
        # Speed with both feet planted is a fall, so it is worth less than a step.
        reward = (
            1.5 * track * (0.25 + 0.75 * max(stepping, clear))
            + 0.8 * clear
            + 0.4 * max(upright, 0.0)
            + 0.2 * height_score
            - 0.5 * lateral * lateral
            - 0.1 * yaw_rate * yaw_rate
            - 0.02 * float(np.dot(action, action))
            - 1e-5 * torque_penalty
            - 0.02 * action_rate
        )

        fell = height < 0.4 or gravity_z > -0.4
        timed_out = self.step_count >= MAX_EPISODE_STEPS
        if fell:
            reward -= 5.0
        self.last_action[:] = action
        return obs, float(reward), bool(fell), bool(timed_out and not fell), {"forward": forward}


def quiet_episode(net, env, obs_mean, obs_var):
    """One episode with the mean action. Returns return, length, and mean forward speed."""
    obs = env.reset()
    total = 0.0
    length = 0
    forward = 0.0
    was_training = net.training
    net.eval()
    try:
        while length < MAX_EPISODE_STEPS:
            normed = (obs - obs_mean) / np.sqrt(obs_var + 1e-8)
            normed = np.clip(normed, -10.0, 10.0).astype(np.float32)
            with torch.no_grad():
                tensor = torch.as_tensor(normed).unsqueeze(0)
                action = net.forward(tensor)[0].squeeze(0).clamp(-1.0, 1.0).numpy()
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            forward += info["forward"]
            length += 1
            if terminated or truncated:
                break
    finally:
        net.train(was_training)
    speed = forward / max(length, 1)
    return total, length, speed


def train(steps: int, save_path: Path, seed: int, resume: Path | None = None):
    env = G1WalkEnv(seed=seed)
    eval_env = G1WalkEnv(seed=seed + 1)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    net = ActorCritic(env.obs_dim, env.act_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    good_actor = {
        name: param.detach().clone()
        for name, param in net.named_parameters()
        if not name.startswith("value")
    }

    obs_mean = np.zeros(env.obs_dim, dtype=np.float64)
    obs_var = np.ones(env.obs_dim, dtype=np.float64)
    obs_count = 1e-4
    if resume is not None:
        saved_net, obs_mean, obs_var = load_policy(resume)
        net.load_state_dict(saved_net.state_dict())
        obs_mean = np.asarray(obs_mean, dtype=np.float64)
        obs_var = np.asarray(obs_var, dtype=np.float64)
        obs_count = 1e6
        net.train()

    def normalize(batch, update=False):
        nonlocal obs_mean, obs_var, obs_count
        raw = np.asarray(batch, dtype=np.float64)
        single = raw.ndim == 1
        if single:
            raw = raw[None, :]
        if update:
            obs_mean, obs_var, obs_count = _running_stats_update(obs_mean, obs_var, obs_count, raw)
        out = (raw - obs_mean) / np.sqrt(obs_var + 1e-8)
        out = np.clip(out, -10.0, 10.0).astype(np.float32)
        return out[0] if single else out

    rollout = 2048
    gamma = 0.99
    lam = 0.95
    obs = env.reset()
    written = 0
    episode_return = 0.0
    episode_length = 0
    episode_forward = 0.0
    finished = []
    update = 0

    while written < steps:
        n = min(rollout, steps - written)
        raw_buf = np.zeros((n, env.obs_dim), dtype=np.float64)
        obs_buf = np.zeros((n, env.obs_dim), dtype=np.float32)
        act_buf = np.zeros((n, env.act_dim), dtype=np.float32)
        logp_buf = np.zeros(n, dtype=np.float32)
        rew_buf = np.zeros(n, dtype=np.float32)
        val_buf = np.zeros(n, dtype=np.float32)
        next_val_buf = np.zeros(n, dtype=np.float32)
        done_buf = np.zeros(n, dtype=np.float32)

        for t in range(n):
            raw_buf[t] = obs
            normed = normalize(obs)
            obs_tensor = torch.as_tensor(normed, device=device).unsqueeze(0)
            with torch.no_grad():
                mean, value = net.forward(obs_tensor)
                std = net.log_std.clamp(-2.5, -1.5).exp()
                dist = torch.distributions.Normal(mean, std)
                raw = dist.sample()
                log_prob = dist.log_prob(raw).sum(-1)
            raw_action = raw.squeeze(0).cpu().numpy()
            applied = np.clip(raw_action, -1.0, 1.0)
            next_obs, reward, terminated, truncated, info = env.step(applied)
            with torch.no_grad():
                if terminated:
                    next_value = 0.0
                else:
                    next_normed = normalize(next_obs)
                    next_tensor = torch.as_tensor(next_normed, device=device).unsqueeze(0)
                    next_value = float(net.forward(next_tensor)[1].item())

            obs_buf[t] = normed
            act_buf[t] = raw_action
            logp_buf[t] = float(log_prob.item())
            rew_buf[t] = reward
            val_buf[t] = float(value.item())
            next_val_buf[t] = next_value
            done_buf[t] = float(terminated or truncated)

            episode_return += reward
            episode_length += 1
            episode_forward += info["forward"]
            if terminated or truncated:
                finished.append((episode_return, episode_length, episode_forward / episode_length))
                episode_return = 0.0
                episode_length = 0
                episode_forward = 0.0
                obs = env.reset()
            else:
                obs = next_obs

        obs_mean, obs_var, obs_count = _running_stats_update(obs_mean, obs_var, obs_count, raw_buf)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in range(n - 1, -1, -1):
            delta = rew_buf[t] + gamma * next_val_buf[t] - val_buf[t]
            last_gae = delta + gamma * lam * (1.0 - done_buf[t]) * last_gae
            advantages[t] = last_gae
        returns = advantages + val_buf
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.as_tensor(obs_buf, device=device)
        act_t = torch.as_tensor(act_buf, device=device)
        old_logp = torch.as_tensor(logp_buf, device=device)
        adv_t = torch.as_tensor(advantages, device=device)
        ret_t = torch.as_tensor(returns, device=device)

        batch = 256
        # The clock already steps. Fit the value function before the actor can
        # cancel that step, and restore the last actor that still completed it.
        fit_value_only = update < 10
        actor = [(name, param) for name, param in net.named_parameters() if not name.startswith("value")]
        if fit_value_only:
            for _, param in actor:
                param.requires_grad_(False)
        try:
            for _ in range(2 if not fit_value_only else 4):
                order = torch.randperm(n)
                for start in range(0, n, batch):
                    idx = order[start : start + batch]
                    new_logp, entropy, value = net.evaluate(obs_t[idx], act_t[idx])
                    ratio = (new_logp - old_logp[idx]).exp()
                    surrogate = torch.min(ratio * adv_t[idx], ratio.clamp(0.8, 1.2) * adv_t[idx])
                    value_loss = (value - ret_t[idx]).pow(2).mean()
                    if fit_value_only:
                        loss = 0.5 * value_loss
                    else:
                        loss = -surrogate.mean() + 0.5 * value_loss - 0.001 * entropy.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
        finally:
            for param in net.parameters():
                param.requires_grad_(True)
        if not fit_value_only:
            _, quiet_length, _ = quiet_episode(net, eval_env, obs_mean, obs_var)
            with torch.no_grad():
                if quiet_length < 100:
                    for name, param in actor:
                        param.copy_(good_actor[name])
                        state = optimizer.state.get(param)
                        if state is None:
                            continue
                        if "exp_avg" in state:
                            state["exp_avg"].zero_()
                        if "exp_avg_sq" in state:
                            state["exp_avg_sq"].zero_()
                    print(f"reverted actor  quiet length {quiet_length:.0f}")
                else:
                    for name, param in actor:
                        good_actor[name] = param.detach().clone()

        written += n
        update += 1
        if finished:
            recent = finished[-20:]
            mean_return = sum(item[0] for item in recent) / len(recent)
            mean_length = sum(item[1] for item in recent) / len(recent)
            mean_speed = sum(item[2] for item in recent) / len(recent)
        else:
            mean_return = episode_return
            mean_length = episode_length
            mean_speed = episode_forward / max(episode_length, 1)
        print(
            f"update {update:4d}  steps {written:8d}  "
            f"return {mean_return:7.2f}  length {mean_length:6.1f}  speed {mean_speed:5.2f}"
        )
        if update % 10 == 0:
            save_checkpoint(save_path, net, obs_mean, obs_var, env.obs_dim, env.act_dim)
            print(f"saved {save_path}")
        if update % 50 == 0:
            quiet_return, quiet_length, quiet_speed = quiet_episode(net, eval_env, obs_mean, obs_var)
            print(
                f"quiet   update {update:4d}  "
                f"return {quiet_return:7.2f}  length {quiet_length:6.1f}  speed {quiet_speed:5.2f}"
            )
        if update % 100 == 0:
            preview_policy(net, obs_mean, obs_var, update)

    save_checkpoint(save_path, net, obs_mean, obs_var, env.obs_dim, env.act_dim)
    print(f"saved {save_path}")


def save_checkpoint(path, net, obs_mean, obs_var, obs_dim, act_dim):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "net": net.state_dict(),
            "obs_mean": obs_mean,
            "obs_var": obs_var,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
        },
        path,
    )


def preview_policy(net, obs_mean, obs_var, update):
    """Show the current policy for one episode, then return to training."""
    import mujoco.viewer

    preview = G1WalkEnv(seed=10_000 + update)
    obs = preview.reset()
    net.eval()
    print(f"viewer  update {update}  (one episode, then training resumes)")
    try:
        with mujoco.viewer.launch_passive(preview.m, preview.d) as viewer:
            viewer.cam.lookat[:] = [0.0, 0.0, 0.7]
            viewer.cam.distance = 2.8
            viewer.cam.azimuth = 140
            viewer.cam.elevation = -15
            while viewer.is_running():
                started = time.time()
                normed = (obs - obs_mean) / np.sqrt(obs_var + 1e-8)
                normed = np.clip(normed, -10.0, 10.0).astype(np.float32)
                with torch.no_grad():
                    tensor = torch.as_tensor(normed).unsqueeze(0)
                    action = net.forward(tensor)[0].squeeze(0).clamp(-1.0, 1.0).numpy()
                obs, _, terminated, truncated, _ = preview.step(action)
                viewer.sync()
                if terminated or truncated:
                    break
                remaining = CONTROL_DT - (time.time() - started)
                if remaining > 0:
                    time.sleep(remaining)
    except RuntimeError as exc:
        print(exc)
        print("Start training with: mjpython walk/train_g1.py")
    finally:
        net.train()


def load_policy(checkpoint: Path):
    """Load a saved walking policy. Raises SystemExit if the file is missing."""
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"no checkpoint at {checkpoint} — train first, then watch")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    net = ActorCritic(int(saved["obs_dim"]), int(saved["act_dim"]))
    net.load_state_dict(saved["net"])
    net.eval()
    print(f"loaded {checkpoint}")
    return net, np.asarray(saved["obs_mean"]), np.asarray(saved["obs_var"])


def play(checkpoint: Path):
    """Open the MuJoCo window and run the policy stored in checkpoint."""
    import mujoco.viewer

    net, mean, var = load_policy(checkpoint)
    env = G1WalkEnv(seed=0)
    obs = env.reset()
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.7]
        viewer.cam.distance = 2.8
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -15
        while viewer.is_running():
            started = time.time()
            normed = (obs - mean) / np.sqrt(var + 1e-8)
            normed = np.clip(normed, -10.0, 10.0).astype(np.float32)
            with torch.no_grad():
                tensor = torch.as_tensor(normed).unsqueeze(0)
                action = net.forward(tensor)[0].squeeze(0).clamp(-1.0, 1.0).numpy()
            obs, _, terminated, truncated, _ = env.step(action)
            viewer.sync()
            if terminated or truncated:
                obs = env.reset()
                viewer.sync()
            remaining = CONTROL_DT - (time.time() - started)
            if remaining > 0:
                time.sleep(remaining)


def main():
    parser = argparse.ArgumentParser(description="Train or play a G1 walking policy")
    parser.add_argument("--steps", type=int, default=2_000_000, help="control steps to train")
    parser.add_argument("--save", type=Path, default=ROOT / "g1_walk.pt")
    parser.add_argument("--play", type=Path, default=None, help="checkpoint to run in the viewer")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="open the viewer and run the saved policy (default: g1_walk.pt)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint to keep training (default: start a new policy)",
    )
    args = parser.parse_args()
    if args.watch:
        play(args.save if args.play is None else args.play)
    elif args.play is not None:
        play(args.play)
    else:
        train(args.steps, args.save, args.seed, args.resume)


if __name__ == "__main__":
    main()
