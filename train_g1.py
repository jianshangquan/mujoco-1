"""Train a Unitree G1 standing policy in MuJoCo.

The scene is models/g1/scene_29dof.xml. Its 29 actuators are torque motors, so the
policy outputs a joint-position offset and this file turns that into torque
with a PD law before writing data.ctrl.

Training is headless. Playback opens the MuJoCo viewer:

    python3 train_g1.py
    mjpython train_g1.py --watch
    mjpython train_g1.py --play g1_stand.pt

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
XML = ROOT / "models" / "g1" / "scene_29dof.xml"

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
        100, 100, 100, 150, 40, 40,
        100, 100, 100, 150, 40, 40,
        200, 40, 40,
        40, 40, 40, 40, 20, 5, 5,
        40, 40, 40, 40, 20, 5, 5,
    ],
    dtype=np.float64,
)
KD = np.array(
    [
        2, 2, 2, 4, 2, 2,
        2, 2, 2, 4, 2, 2,
        5, 2, 2,
        1, 1, 1, 1, 0.5, 0.2, 0.2,
        1, 1, 1, 1, 0.5, 0.2, 0.2,
    ],
    dtype=np.float64,
)

ACTION_SCALE = 0.25
CONTROL_DT = 0.02
PHYSICS_DT = 0.002
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))
MAX_EPISODE_STEPS = 1000  # 20 seconds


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
        self.value = nn.Linear(256, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def forward(self, obs: torch.Tensor):
        hidden = self.backbone(obs)
        return self.mu(hidden), self.value(hidden).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        mean, value = self.forward(obs)
        std = self.log_std.clamp(-3.0, 0.5).exp()
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value


class G1StandEnv:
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
        self.foot_geom_ids = self._foot_spheres()

        self.obs_dim = 3 + 3 + 3 + self.nu + self.nu + self.nu
        self.act_dim = self.nu
        self.last_action = np.zeros(self.nu, dtype=np.float64)
        self.step_count = 0
        self.stand_height = 0.75

    def _foot_spheres(self):
        ids = []
        for geom_id in range(self.m.ngeom):
            if self.m.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_SPHERE:
                continue
            body = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[geom_id]) or ""
            if "ankle_roll" in body:
                ids.append(geom_id)
        if len(ids) < 4:
            raise RuntimeError("foot contact spheres were not found on the ankle bodies")
        return np.array(ids, dtype=int)

    def _plant_feet(self):
        self.d.qpos[2] = 0.85
        mujoco.mj_forward(self.m, self.d)
        radii = self.m.geom_size[self.foot_geom_ids, 0]
        bottom = np.min(self.d.geom_xpos[self.foot_geom_ids, 2] - radii)
        self.d.qpos[2] -= bottom - 0.002
        mujoco.mj_forward(self.m, self.d)
        self.stand_height = float(self.d.qpos[2])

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
        obs = np.concatenate(
            [gravity, gyro, linear, q - self.q_stand, qd, self.last_action]
        )
        return obs.astype(np.float32)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        target = np.clip(self.q_stand + action * ACTION_SCALE, self.q_low, self.q_high)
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
        height_score = float(np.exp(-((height - self.stand_height) ** 2) / 0.05))
        action_rate = float(np.dot(action - self.last_action, action - self.last_action))
        joint_speed = float(np.dot(self.d.qvel[6:], self.d.qvel[6:]))
        reward = (
            upright
            + 0.5 * height_score
            - 1e-5 * torque_penalty
            - 1e-3 * joint_speed
            - 0.02 * action_rate
        )

        fell = height < 0.45 or gravity_z > -0.5
        timed_out = self.step_count >= MAX_EPISODE_STEPS
        if fell:
            reward -= 1.0
        self.last_action[:] = action
        return obs, float(reward), bool(fell), bool(timed_out and not fell), {}


def train(steps: int, save_path: Path, seed: int):
    env = G1StandEnv(seed=seed)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    net = ActorCritic(env.obs_dim, env.act_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)

    obs_mean = np.zeros(env.obs_dim, dtype=np.float64)
    obs_var = np.ones(env.obs_dim, dtype=np.float64)
    obs_count = 1e-4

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
    finished_returns = []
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
                std = net.log_std.clamp(-3.0, 0.5).exp()
                dist = torch.distributions.Normal(mean, std)
                raw = dist.sample()
                log_prob = dist.log_prob(raw).sum(-1)
            raw_action = raw.squeeze(0).cpu().numpy()
            applied = np.clip(raw_action, -1.0, 1.0)
            next_obs, reward, terminated, truncated, _ = env.step(applied)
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
            if terminated or truncated:
                finished_returns.append((episode_return, episode_length))
                episode_return = 0.0
                episode_length = 0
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
        for _ in range(10):
            order = torch.randperm(n)
            for start in range(0, n, batch):
                idx = order[start : start + batch]
                new_logp, entropy, value = net.evaluate(obs_t[idx], act_t[idx])
                ratio = (new_logp - old_logp[idx]).exp()
                surrogate = torch.min(ratio * adv_t[idx], ratio.clamp(0.8, 1.2) * adv_t[idx])
                value_loss = (value - ret_t[idx]).pow(2).mean()
                loss = -surrogate.mean() + 0.5 * value_loss - 0.01 * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

        written += n
        update += 1
        if finished_returns:
            recent = finished_returns[-20:]
            mean_return = sum(item[0] for item in recent) / len(recent)
            mean_length = sum(item[1] for item in recent) / len(recent)
        else:
            mean_return = episode_return
            mean_length = episode_length
        print(
            f"update {update:4d}  steps {written:8d}  "
            f"return {mean_return:7.2f}  length {mean_length:6.1f}"
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "net": net.state_dict(),
            "obs_mean": obs_mean,
            "obs_var": obs_var,
            "obs_dim": env.obs_dim,
            "act_dim": env.act_dim,
        },
        save_path,
    )
    print(f"saved {save_path}")


def watch():
    """Open the MuJoCo window and hold the standing pose. Resets after a fall."""
    import mujoco.viewer

    env = G1StandEnv(seed=0)
    env.reset()
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.7]
        viewer.cam.distance = 2.8
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -15
        while viewer.is_running():
            started = time.time()
            _, _, terminated, truncated, _ = env.step(np.zeros(env.act_dim))
            viewer.sync()
            if terminated or truncated:
                env.reset()
                viewer.sync()
            remaining = CONTROL_DT - (time.time() - started)
            if remaining > 0:
                time.sleep(remaining)


def play(checkpoint: Path):
    import mujoco.viewer

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env = G1StandEnv(seed=0)
    net = ActorCritic(saved["obs_dim"], saved["act_dim"])
    net.load_state_dict(saved["net"])
    net.eval()
    mean = saved["obs_mean"]
    var = saved["obs_var"]

    obs = env.reset()
    with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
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
    parser = argparse.ArgumentParser(description="Train or play a G1 standing policy")
    parser.add_argument("--steps", type=int, default=2_000_000, help="control steps to train")
    parser.add_argument("--save", type=Path, default=ROOT / "g1_stand.pt")
    parser.add_argument("--play", type=Path, default=None, help="checkpoint to run in the viewer")
    parser.add_argument("--watch", action="store_true", help="open the viewer on the standing pose")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.watch:
        watch()
    elif args.play is not None:
        play(args.play)
    else:
        train(args.steps, args.save, args.seed)


if __name__ == "__main__":
    main()
