"""Train a Unitree G1 standing policy in MuJoCo.

The scene is models/g1/scene_29dof.xml. Its 29 actuators are torque motors, so the
policy outputs a joint-position offset and this file turns that into torque
with a PD law before writing data.ctrl.

Training is headless. Playback opens the MuJoCo viewer and runs a saved
checkpoint (g1_stand.pt by default):

    python3 stand/train_g1.py
    mjpython stand/train_g1.py --watch
    mjpython stand/train_g1.py --play stand/g1_stand.pt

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

ACTION_SCALE = 0.15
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
        nn.init.zeros_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        self.value = nn.Linear(256, 1)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.8))

    def forward(self, obs: torch.Tensor):
        hidden = self.backbone(obs)
        return self.mu(hidden), self.value(hidden).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        mean, value = self.forward(obs)
        std = self.log_std.clamp(-3.0, -2.5).exp()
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
        self.foot_geom_ids = self._foot_soles()

        self.obs_dim = 3 + 3 + 3 + self.nu + self.nu + self.nu
        self.act_dim = self.nu
        self.last_action = np.zeros(self.nu, dtype=np.float64)
        self.step_count = 0
        self.stand_height = 0.75

    def _foot_soles(self):
        ids = []
        for name in ("left_sole", "right_sole"):
            geom_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                raise RuntimeError(f"foot sole {name} was not found")
            ids.append(geom_id)
        return np.array(ids, dtype=int)

    def _feet_planted(self):
        planted = np.zeros(len(self.foot_geom_ids), dtype=bool)
        for i in range(self.d.ncon):
            contact = self.d.contact[i]
            for k, geom in enumerate(self.foot_geom_ids):
                if contact.geom1 == geom or contact.geom2 == geom:
                    planted[k] = True
        return float(planted.mean()) if planted.size else 0.0

    def _plant_feet(self):
        self.d.qpos[2] = 0.85
        mujoco.mj_forward(self.m, self.d)
        bottoms = []
        for geom_id in self.foot_geom_ids:
            half_height = self.m.geom_size[geom_id, 2]
            bottoms.append(self.d.geom_xpos[geom_id, 2] - half_height)
        self.d.qpos[2] -= min(bottoms) - 0.002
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
        slide = float(self.d.qvel[0] ** 2 + self.d.qvel[1] ** 2)
        tip = float(self.d.qvel[3] ** 2 + self.d.qvel[4] ** 2)
        pose = float(np.dot(self.d.qpos[7:] - self.q_stand, self.d.qpos[7:] - self.q_stand))
        # 1 when the pelvis is still, near 0 while it is tipping or sliding.
        still = float(np.exp(-(tip + 4.0 * slide)))
        feet = self._feet_planted()
        reward = (
            1.0
            + 0.5 * upright
            + 0.25 * height_score
            + 0.5 * feet
            + 0.5 * max(upright, 0.0) * still
            - 0.05 * float(np.dot(action, action))
            - 0.02 * pose
            - 1e-5 * torque_penalty
            - 5e-4 * joint_speed
            - 0.02 * action_rate
        )

        fell = height < 0.45 or gravity_z > -0.5
        timed_out = self.step_count >= MAX_EPISODE_STEPS
        if fell:
            reward -= 10.0
        self.last_action[:] = action
        return obs, float(reward), bool(fell), bool(timed_out and not fell), {}


def quiet_episode(net, env, obs_mean, obs_var):
    """One episode with the mean action, so exploration noise does not cut it short."""
    obs = env.reset()
    total = 0.0
    length = 0
    was_training = net.training
    net.eval()
    try:
        while length < MAX_EPISODE_STEPS:
            normed = (obs - obs_mean) / np.sqrt(obs_var + 1e-8)
            normed = np.clip(normed, -10.0, 10.0).astype(np.float32)
            with torch.no_grad():
                tensor = torch.as_tensor(normed).unsqueeze(0)
                action = net.forward(tensor)[0].squeeze(0).clamp(-1.0, 1.0).numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            length += 1
            if terminated or truncated:
                break
    finally:
        net.train(was_training)
    return total, length


def train(steps: int, save_path: Path, seed: int, resume: Path | None = None):
    env = G1StandEnv(seed=seed)
    eval_env = G1StandEnv(seed=seed + 1)
    torch.manual_seed(seed)
    device = torch.device("cpu")
    net = ActorCritic(env.obs_dim, env.act_dim).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)

    obs_mean = np.zeros(env.obs_dim, dtype=np.float64)
    obs_var = np.ones(env.obs_dim, dtype=np.float64)
    obs_count = 1e-4
    if resume is not None:
        saved_net, obs_mean, obs_var = load_policy(resume)
        net.load_state_dict(saved_net.state_dict())
        obs_mean = np.asarray(obs_mean, dtype=np.float64)
        obs_var = np.asarray(obs_var, dtype=np.float64)
        obs_count = 1e6
        # The critic was fit to a different reward. Keep the actor, relearn the values.
        net.value.reset_parameters()
        net.train()
        print("reset value head")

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
    gamma = 0.995
    lam = 0.98
    obs = env.reset()
    written = 0
    episode_return = 0.0
    episode_length = 0
    finished_returns = []
    update = 0
    best_length = -1.0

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
                std = net.log_std.clamp(-3.0, -2.5).exp()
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
        # The crouch already stands. Fit the value function before the actor is
        # allowed to move, or the first updates walk it off that stand.
        fit_value_only = update < 20
        actor = [(name, param) for name, param in net.named_parameters() if not name.startswith("value")]
        actor_snapshot = [param.detach().clone() for _, param in actor]
        if fit_value_only:
            for _, param in actor:
                param.requires_grad_(False)
        try:
            for _ in range(1 if not fit_value_only else 4):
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
                        loss = -surrogate.mean() + 0.5 * value_loss - 0.0001 * entropy.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
        finally:
            for param in net.parameters():
                param.requires_grad_(True)
        if not fit_value_only:
            _, quiet_length = quiet_episode(net, eval_env, obs_mean, obs_var)
            if quiet_length < 400:
                with torch.no_grad():
                    for (_, param), saved in zip(actor, actor_snapshot):
                        param.copy_(saved)
                        state = optimizer.state.get(param)
                        if state is None:
                            continue
                        if "exp_avg" in state:
                            state["exp_avg"].zero_()
                        if "exp_avg_sq" in state:
                            state["exp_avg_sq"].zero_()
                print(f"reverted actor  quiet length {quiet_length:.0f}")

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
        if update % 10 == 0:
            save_checkpoint(save_path, net, obs_mean, obs_var, env.obs_dim, env.act_dim)
            print(f"saved {save_path}")
        if update % 50 == 0:
            quiet_return, quiet_length = quiet_episode(net, eval_env, obs_mean, obs_var)
            print(
                f"quiet   update {update:4d}  "
                f"return {quiet_return:7.2f}  length {quiet_length:6.1f}"
            )
            if quiet_length > best_length:
                best_length = quiet_length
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

    preview = G1StandEnv(seed=10_000 + update)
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
        print("Start training with: mjpython train_g1.py")
    finally:
        net.train()


def load_policy(checkpoint: Path):
    """Load a saved standing policy. Raises SystemExit if the file is missing."""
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
    env = G1StandEnv(seed=0)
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
    parser = argparse.ArgumentParser(description="Train or play a G1 standing policy")
    parser.add_argument("--steps", type=int, default=2_000_000, help="control steps to train")
    parser.add_argument("--save", type=Path, default=ROOT / "g1_stand.pt")
    parser.add_argument("--play", type=Path, default=None, help="checkpoint to run in the viewer")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="open the viewer and run the saved policy (default: g1_stand.pt)",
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
