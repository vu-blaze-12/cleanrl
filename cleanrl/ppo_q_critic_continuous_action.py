import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tqdm
import tyro
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

try:
    import dm_control
    import shimmy

    gym.register_envs((shimmy, dm_control))
except ImportError as e:
    print(e)


torch.set_float32_matmul_precision("high")


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    wandb_project_name: str = "cleanRL"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    track: bool = True
    wandb_entity: str | None = None
    wandb_group: str = ""
    wandb_sync_tensorboard: bool = False
    config_path: str = ""
    log_dir: str = "runs"

    env_id: str = "HalfCheetah-v5"
    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    num_envs: int = 1
    num_steps: int = 2048
    anneal_lr: bool = True
    gamma: float = 0.99
    return_lambda: float = 0.95
    gae_lambda: float | None = None
    """Optional alias for return_lambda, for compatibility with existing PPO sweep configs."""
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    # Filled at runtime.
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0

    critic_type: Literal["vf", "qf", "q_avg_reg", "q_expected_reg"] = "vf"
    q_reg_coef: float = 0.0
    return_type: Literal[
        "gae",
        "expected_sarsa",
        "sampled_sarsa",
        "expected_sarsa_boosting",
    ] = "gae"

    adv_base_pi: Literal["old", "new"] = "old"
    q_mc_samples: int = 4
    """Number of action samples used to estimate E_{a~pi}[Q(s,a)]."""

    log_freq: int = 1
    avg_returns_last_k: int = 20
    bootstrap_truncation: bool = True

    state_dependent_log_std: bool = False
    log_std_min: float = -1.5


def make_env(env_id: str, idx: int, capture_video: bool, run_name: str, gamma: float):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)

        env = gym.wrappers.FlattenObservation(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(
            env,
            lambda obs: np.clip(obs, -10, 10),
            observation_space=gym.spaces.Box(
                low=-10,
                high=10,
                shape=env.observation_space.shape,
                dtype=np.float32,
            ),
        )
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return thunk


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def sample_actions(mean: torch.Tensor, logstd: torch.Tensor, num_samples: int) -> torch.Tensor:
    """Return K action samples with shape [K, B, A]."""
    return Normal(mean, torch.exp(logstd)).sample((num_samples,))


def batched_q(
    get_q,
    obs: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    """Evaluate Q for actions shaped [K, B, A], returning [K, B]."""
    num_samples, batch_size, action_dim = actions.shape
    obs_expanded = (
        obs.unsqueeze(0)
        .expand(num_samples, batch_size, obs.shape[-1])
        .reshape(num_samples * batch_size, -1)
    )
    actions_flat = actions.reshape(num_samples * batch_size, action_dim)
    return get_q(obs_expanded, actions_flat).view(num_samples, batch_size)


class Agent(nn.Module):
    def __init__(self, n_obs: int, n_act: int, critic_type: str, args):
        super().__init__()
        self.n_act = n_act
        self.critic_type = critic_type
        self.is_q_critic = critic_type in {"qf", "q_avg_reg", "q_expected_reg"}
        self.state_dependent_log_std = args.state_dependent_log_std
        self.log_std_min = args.log_std_min
        self.log_std_max = args.log_std_max

        self.actor_backbone = nn.Sequential(
            layer_init(nn.Linear(n_obs, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
        )
        self.actor_mean = layer_init(nn.Linear(64, n_act), std=0.01)
        
        if self.state_dependent_log_std:
            self.actor_logstd = layer_init(nn.Linear(64, n_act), std=0.01)
        else:
            self.actor_logstd = nn.Parameter(torch.zeros(1, n_act))

        critic_input_dim = n_obs + n_act if self.is_q_critic else n_obs
        self.critic = nn.Sequential(
            layer_init(nn.Linear(critic_input_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )

    def get_dist(self, obs: torch.Tensor):
        hidden = self.actor_backbone(obs)
        action_mean = self.actor_mean(hidden)

        if self.state_dependent_log_std:
            action_logstd = self.actor_logstd(hidden)
            action_logstd = torch.tanh(action_logstd)
            action_logstd = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (action_logstd + 1.0)
        else:
            action_logstd = self.actor_logstd.expand_as(action_mean)

        dist = Normal(action_mean, torch.exp(action_logstd))
        return dist, action_mean, action_logstd

    def get_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([obs, action], dim=-1)).view(-1)

    def get_vq(
        self,
        obs: torch.Tensor,
        num_samples: int,
        action_mean: torch.Tensor | None = None,
        action_logstd: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action_mean is None or action_logstd is None:
            _, action_mean, action_logstd = self.get_dist(obs)
        actions = sample_actions(action_mean, action_logstd, num_samples)
        return batched_q(self.get_q, obs, actions).mean(dim=0)

    def get_value(self, obs: torch.Tensor, q_mc_samples: int) -> torch.Tensor:
        if self.is_q_critic:
            return self.get_vq(obs, q_mc_samples).view(-1, 1)
        return self.critic(obs)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        q_mc_samples: int,
        action: torch.Tensor | None = None,
    ):
        dist, action_mean, action_logstd = self.get_dist(obs)
        if action is None:
            action = dist.sample()

        logprob = dist.log_prob(action).sum(dim=1)
        entropy = dist.entropy().sum(dim=1)

        if self.is_q_critic:
            q_pred = self.get_q(obs, action)
            vq_actions_kba = sample_actions(action_mean, action_logstd, q_mc_samples)
            value = batched_q(self.get_q, obs, vq_actions_kba).mean(dim=0)
            stored_vq_actions = vq_actions_kba.permute(1, 0, 2).contiguous()
        else:
            value = self.critic(obs).view(-1)
            q_pred = value
            stored_vq_actions = torch.zeros(
                obs.shape[0],
                q_mc_samples,
                self.n_act,
                device=obs.device,
                dtype=obs.dtype,
            )

        return (
            action,
            logprob,
            entropy,
            value,
            q_pred,
            stored_vq_actions,
            action_mean,
            action_logstd,
        )


def get_final_observation(infos, idx):
    if "final_obs" in infos:
        return infos["final_obs"][idx]

    if "final_observation" in infos:
        return infos["final_observation"][idx]

    raise KeyError(
        "bootstrap_truncation=True requires "
        "'final_obs' or 'final_observation' in infos."
    )



def compute_returns_and_advantages(
    args,
    next_done,
    rewards,
    dones,
    values,
    old_qpred,
    next_values,
    next_qpred,
    terminations,
):

    with torch.no_grad():
        rollout_values = values[:-1]
        returns = torch.zeros_like(rewards)
        gae_advantages = torch.zeros_like(rewards)

        last_return = old_qpred[-1] if args.return_type == "sampled_sarsa" else values[-1]
        last_gae = torch.zeros_like(values[-1])

        for t in reversed(range(args.num_steps)):
            bootstrap_mask = (~terminations[t]).float()

            if t == args.num_steps - 1:
                recursion_mask = (~next_done).float()
            else:
                recursion_mask = (~dones[t + 1]).float()

            current_value = values[t]
            next_value = next_values[t]
            next_q = next_qpred[t]

            if args.return_type == "gae":
                return_t = last_return
            elif args.return_type == "expected_sarsa":
                return_t = (
                    rewards[t]
                    + args.gamma * bootstrap_mask * next_value
                    + args.gamma * args.return_lambda * recursion_mask * (last_return - next_value)
                )
            elif args.return_type == "sampled_sarsa":
                return_t = (
                    rewards[t]
                    + args.gamma * bootstrap_mask * next_q
                    + args.gamma * args.return_lambda * recursion_mask * (last_return - next_q)
                )
            elif args.return_type == "expected_sarsa_boosting":
                return_t = (
                    rewards[t]
                    + args.gamma * bootstrap_mask * next_value
                    + args.gamma * args.return_lambda * recursion_mask * (last_return - next_q)
                )
            else:
                raise ValueError(f"Unknown return_type: {args.return_type}")

            delta = rewards[t] + args.gamma * bootstrap_mask * next_value - current_value
            gae_t = delta + args.gamma * args.return_lambda * recursion_mask * last_gae

            returns[t] = return_t
            gae_advantages[t] = gae_t
            last_return = return_t
            last_gae = gae_t

        gae_returns = rollout_values + gae_advantages
        if args.return_type == "gae":
            returns = gae_returns

        advantages = returns - rollout_values

    return returns, advantages, gae_advantages, gae_returns


def record_episode_returns(infos: dict, avg_returns: deque[float]) -> None:
    if "final_info" not in infos:
        return
    final_info = infos["final_info"]

    if isinstance(final_info, dict) and "_episode" in final_info:
        finished = np.nonzero(final_info["_episode"])[0]
        for episodic_return in final_info["episode"]["r"][finished]:
            avg_returns.append(float(np.asarray(episodic_return).reshape(())))
        return

    for info in final_info:
        if info is not None and "episode" in info:
            avg_returns.append(float(np.asarray(info["episode"]["r"]).reshape(())))


def main():
    args = tyro.cli(Args)
    if args.gae_lambda is not None:
        args.return_lambda = args.gae_lambda
    print(args)

    q_critic_types = {"qf", "q_avg_reg", "q_expected_reg"}
    q_return_types = {
        "expected_sarsa",
        "sampled_sarsa",
        "expected_sarsa_boosting",
    }
    is_q_critic = args.critic_type in q_critic_types

    if args.return_type in q_return_types and not is_q_critic:
        raise SystemExit(
            f"return_type='{args.return_type}' requires a Q critic: "
            f"{sorted(q_critic_types)}."
        )
    if args.q_reg_coef != 0.0 and args.critic_type in {"vf", "qf"}:
        raise SystemExit(
            f"q_reg_coef={args.q_reg_coef} has no effect with "
            f"critic_type='{args.critic_type}'."
        )
    if not is_q_critic and args.adv_base_pi != "old":
        raise SystemExit("For critic_type='vf', adv_base_pi must be 'old'.")
    if args.q_mc_samples < 1:
        raise SystemExit("q_mc_samples must be at least 1.")

    args.batch_size = args.num_envs * args.num_steps
    if args.minibatch_size == 0:
        if args.batch_size % args.num_minibatches != 0:
            raise SystemExit("batch_size must be divisible by num_minibatches.")
        args.minibatch_size = args.batch_size // args.num_minibatches
    elif args.batch_size % args.minibatch_size != 0:
        raise SystemExit("batch_size must be divisible by minibatch_size.")

    args.num_iterations = args.total_timesteps // args.batch_size
    if args.num_iterations < 1:
        raise SystemExit("total_timesteps must be at least one rollout batch.")

    raw_env = gym.make(args.env_id)
    action_high = float(raw_env.action_space.high[0])
    action_low = float(raw_env.action_space.low[0])
    raw_env.close()
    action_scale = (action_high - action_low) / 2.0
    if not np.isfinite(action_scale) or action_scale <= 0:
        raise ValueError(
            f"invalid action scale derived from action bounds: "
            f"low={action_low}, high={action_high}"
        )
    args.log_std_max = math.log(0.8 * action_scale)
    if args.state_dependent_log_std and args.log_std_min >= args.log_std_max:
        raise ValueError(
            f"log_std_min must be less than "
            f"log_std_max={args.log_std_max:.4f}; "
            f"got {args.log_std_min}"
        )

    hp_group = [
        "env_id",
        "return_lambda",
        "total_timesteps",
        "learning_rate",
        "anneal_lr",
        "clip_coef",
        "max_grad_norm",
        "num_minibatches",
        "update_epochs",
        "ent_coef",
        "vf_coef",
        "q_reg_coef",
        "critic_type",
        "return_type",
        "adv_base_pi",
        "q_mc_samples",
        "state_dependent_log_std",
        "log_std_min",
        "log_std_max",
    ]
    args.hp_args = ",".join(f"{key}={getattr(args, key)}" for key in hp_group)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = os.path.join(args.log_dir, run_name)

    wandb = None
    if args.track:
        import wandb as wandb_module

        wandb = wandb_module
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=args.wandb_sync_tensorboard,
            config=vars(args),
            name=run_name,
            group=args.wandb_group or None,
            monitor_gym=True,
            save_code=True,
        )
        wandb.define_metric("global_step")
        wandb.define_metric("charts/*", step_metric="global_step")
        wandb.define_metric("losses/*", step_metric="global_step")
        wandb.define_metric("rollout/*", step_metric="global_step")

    writer = SummaryWriter(run_dir)
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, i, args.capture_video, run_name, args.gamma) for i in range(args.num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )

    if not isinstance(envs.single_action_space, gym.spaces.Box):
        raise TypeError("Only continuous Box action spaces are supported.")

    n_obs = math.prod(envs.single_observation_space.shape)
    n_act = math.prod(envs.single_action_space.shape)


    agent = Agent(n_obs, n_act, args.critic_type, args).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    obs_buf = torch.zeros((args.num_steps, args.num_envs, n_obs), device=device)
    actions_buf = torch.zeros((args.num_steps, args.num_envs, n_act), device=device)
    logprobs_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards_buf = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.bool, device=device)
    values_buf = torch.zeros((args.num_steps+1, args.num_envs), device=device)
    old_qpred_buf = torch.zeros((args.num_steps+1, args.num_envs), device=device)
    old_vq_actions_buf = torch.zeros((args.num_steps, args.num_envs, args.q_mc_samples, n_act), device=device)

    terminations_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.bool, device=device)
    real_next_obs_buf = torch.zeros((args.num_steps, args.num_envs, n_obs), dtype=torch.float32, device=device)

    avg_returns: deque[float] = deque(maxlen=args.avg_returns_last_k)
    global_step = 0
    start_time = time.time()

    reset_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.as_tensor(reset_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, dtype=torch.bool, device=device)

    stat_names = [
        "approx_kl",
        "clipfrac",
        "entropy_loss",
        "pg_loss",
        "v_loss",
        "q_reg_loss",
        "grad_norm",
        "old_approx_kl",
        "critic_clipfrac",
    ]

    progress = tqdm.tqdm(range(1, args.num_iterations + 1))

    for iteration in progress:
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        # --------------------------------------------------------------
        # Rollout
        # --------------------------------------------------------------
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            dones_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value, q_pred, old_vq_actions, _, _ = agent.get_action_and_value(next_obs, args.q_mc_samples)

            actions_buf[step] = action
            logprobs_buf[step] = logprob
            values_buf[step] = value
            old_qpred_buf[step] = q_pred
            old_vq_actions_buf[step] = old_vq_actions

            next_obs_np, reward_np, terminations, truncations, infos = envs.step(action.detach().cpu().numpy())
            next_done_np = np.logical_or(terminations, truncations)
            real_next_obs = np.array(next_obs_np, copy=True)
            if args.bootstrap_truncation:
                for idx, trunc in enumerate(truncations):
                    if trunc:
                        real_next_obs[idx] = get_final_observation(infos, idx)

            terminations_buf[step] = torch.as_tensor(terminations, dtype=torch.bool, device=device)
            real_next_obs_buf[step] = torch.as_tensor(real_next_obs, dtype=torch.float32, device=device)

            rewards_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(next_done_np, dtype=torch.bool, device=device)

            record_episode_returns(infos, avg_returns)

        with torch.no_grad():
            values_buf[args.num_steps] = agent.get_value(next_obs, args.q_mc_samples).view(-1)
            if is_q_critic:
                next_dist, _, _ = agent.get_dist(next_obs)
                next_action = next_dist.sample()
                old_qpred_buf[args.num_steps] = agent.get_q(next_obs, next_action).view(-1)
            else:
                old_qpred_buf[args.num_steps] = values_buf[args.num_steps]

        next_values = values_buf[1:].clone()
        next_qpred = old_qpred_buf[1:].clone()

        # only compute for truncated boundary
        if args.bootstrap_truncation:
            truncated_buf = (~terminations_buf) & torch.stack(
                [dones_buf[t + 1] if t < args.num_steps - 1 else next_done for t in range(args.num_steps)],
                dim=0
            )

            truncated_indices = truncated_buf.nonzero(as_tuple=False)

            if truncated_indices.numel() > 0:
                truncated_obs = real_next_obs_buf[truncated_indices[:, 0], truncated_indices[:, 1]]

                with torch.no_grad():
                    truncated_values = agent.get_value(truncated_obs, args.q_mc_samples).view(-1)

                    if is_q_critic:
                        truncated_dist, _, _ = agent.get_dist(truncated_obs)
                        truncated_actions = truncated_dist.sample()
                        truncated_qpred = agent.get_q(truncated_obs, truncated_actions).view(-1)
                    else:
                        truncated_qpred = truncated_values
                
                next_values[truncated_indices[:, 0], truncated_indices[:, 1]] = truncated_values
                next_qpred[truncated_indices[:, 0], truncated_indices[:, 1]] = truncated_qpred

        # --------------------------------------------------------------
        # Returns and advantages: no network calls inside.
        # --------------------------------------------------------------
        returns, advantages, gae_advantages, gae_returns = compute_returns_and_advantages(
            args,
            next_done,
            rewards_buf,
            dones_buf,
            values_buf,
            old_qpred_buf,
            next_values,
            next_qpred,
            terminations_buf
        )

        # Flatten rollout tensors once.
        b_obs = obs_buf.reshape(args.batch_size, n_obs)
        b_actions = actions_buf.reshape(args.batch_size, n_act)
        b_logprobs = logprobs_buf.reshape(args.batch_size)
        b_returns = returns.reshape(args.batch_size)
        b_advantages = advantages.reshape(args.batch_size)
        b_values = values_buf[:-1].reshape(args.batch_size)
        b_old_qpred = old_qpred_buf[:-1].reshape(args.batch_size)
        b_gae_advantages = gae_advantages.reshape(args.batch_size)
        b_old_vq_actions = old_vq_actions_buf.reshape(
            args.batch_size,
            args.q_mc_samples,
            n_act,
        )

        # --------------------------------------------------------------
        # PPO update
        # --------------------------------------------------------------
        mb_stats = {name: [] for name in stat_names}
        stop_early = False

        for _epoch in range(args.update_epochs):
            indices = torch.randperm(args.batch_size, device=device)

            for start in range(0, args.batch_size, args.minibatch_size):
                mb_inds = indices[start : start + args.minibatch_size]

                mb_obs = b_obs[mb_inds]
                mb_actions = b_actions[mb_inds]
                mb_old_logprobs = b_logprobs[mb_inds]
                mb_returns = b_returns[mb_inds]
                mb_old_values = b_values[mb_inds]
                mb_old_qpred = b_old_qpred[mb_inds]
                mb_old_vq_actions = b_old_vq_actions[mb_inds]

                _, newlogprob, entropy, newvalue, newq_pred, new_vq_actions, _, _ = agent.get_action_and_value(
                    mb_obs,
                    args.q_mc_samples,
                    action=mb_actions,
                )

                logratio = newlogprob - mb_old_logprobs
                ratio = logratio.exp()

                old_vq = mb_old_values.detach()
                new_vq = newvalue.view(-1)

                if is_q_critic:
                    if args.adv_base_pi == "old":
                        advantage_base = old_vq
                    else:
                        with torch.no_grad():
                            new_actions_kba = new_vq_actions.permute(1, 0, 2)
                            advantage_base = batched_q(agent.get_q, mb_obs, new_actions_kba).mean(dim=0)
                    mb_advantages = (mb_returns.detach() - advantage_base).detach()
                else:
                    mb_advantages = (mb_returns - old_vq).detach()

                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

                pg_loss_1 = -mb_advantages * ratio
                pg_loss_2 = -mb_advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg_loss_1, pg_loss_2).mean()

                critic_pred = newq_pred.view(-1) if is_q_critic else new_vq
                critic_pred_old = (mb_old_qpred.detach() if is_q_critic else old_vq)

                if args.clip_vloss:
                    critic_loss_unclipped = (critic_pred - mb_returns) ** 2
                    critic_pred_clipped = critic_pred_old + torch.clamp(
                        critic_pred - critic_pred_old,
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    critic_loss_clipped = (critic_pred_clipped - mb_returns) ** 2
                    v_loss = 0.5 * torch.max(critic_loss_unclipped,critic_loss_clipped).mean()
                    critic_clipfrac = (
                        (critic_pred - critic_pred_old).abs() > args.clip_coef
                    ).float().mean()
                else:
                    v_loss = 0.5 * ((critic_pred - mb_returns) ** 2).mean()
                    critic_clipfrac = mb_returns.new_full((), float("nan"))

                if args.critic_type == "q_avg_reg":
                    current_actions_kba = new_vq_actions.permute(1, 0, 2)
                    sampled_qs = batched_q(agent.get_q, mb_obs, current_actions_kba)
                    q_center = sampled_qs.mean(dim=0, keepdim=True).detach()
                    q_reg_loss = ((sampled_qs - q_center) ** 2).mean()

                elif (args.critic_type == "q_expected_reg" and args.q_reg_coef != 0.0):
                    # Reuse the exact old-policy samples collected during
                    # rollout. Do not resample them during PPO epochs.
                    old_actions_kba = mb_old_vq_actions.permute(1, 0, 2).contiguous()
                    new_q_bar_old_pi = batched_q(
                        agent.get_q,
                        mb_obs,
                        old_actions_kba,
                    ).mean(dim=0)

                    if args.clip_vloss:
                        qbar_loss_unclipped = (new_q_bar_old_pi - mb_returns) ** 2
                        qbar_clipped = old_vq + torch.clamp(
                            new_q_bar_old_pi - old_vq,
                            -args.clip_coef,
                            args.clip_coef,
                        )
                        qbar_loss_clipped = (qbar_clipped - mb_returns) ** 2
                        q_reg_loss = 0.5 * torch.max(qbar_loss_unclipped, qbar_loss_clipped).mean()
                    else:
                        q_reg_loss = 0.5 * ((new_q_bar_old_pi - mb_returns) ** 2).mean()
                else:
                    q_reg_loss = mb_returns.new_zeros(())

                entropy_loss = entropy.mean()
                loss = (
                    pg_loss
                    - args.ent_coef * entropy_loss
                    + args.vf_coef * v_loss
                    + args.q_reg_coef * q_reg_loss
                )

                optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    agent.parameters(),
                    args.max_grad_norm,
                )
                optimizer.step()

                current_stats = {
                    "approx_kl": approx_kl.detach(),
                    "clipfrac": clipfrac.detach(),
                    "entropy_loss": entropy_loss.detach(),
                    "pg_loss": pg_loss.detach(),
                    "v_loss": v_loss.detach(),
                    "q_reg_loss": q_reg_loss.detach(),
                    "grad_norm": grad_norm.detach(),
                    "old_approx_kl": old_approx_kl.detach(),
                    "critic_clipfrac": critic_clipfrac.detach(),
                }
                for name, value in current_stats.items():
                    mb_stats[name].append(value)

                if args.target_kl is not None and approx_kl > args.target_kl:
                    stop_early = True
                    break

            if stop_early:
                break

        # --------------------------------------------------------------
        # Logging
        # --------------------------------------------------------------
        if iteration % args.log_freq == 0:
            elapsed = max(time.time() - start_time, 1e-8)
            speed = global_step / elapsed
            avg_return = (
                float(np.mean(avg_returns))
                if len(avg_returns) > 0
                else float("nan")
            )
            update_stats = {
                name: torch.stack(values).mean()
                for name, values in mb_stats.items()
                if values
            }

            logs = {
                "global_step": global_step,
                "charts/episodic_return": avg_return,
                "charts/running_reward": avg_return,
                "charts/SPS": speed,
                "charts/learning_rate": optimizer.param_groups[0]["lr"],
                "losses/policy_loss": float(update_stats["pg_loss"].detach().cpu().item()),
                "losses/critic_loss": float(update_stats["v_loss"].detach().cpu().item()),
                "losses/q_reg_loss": float(update_stats["q_reg_loss"].detach().cpu().item()),
                "losses/entropy": float(update_stats["entropy_loss"].detach().cpu().item()),
                "losses/old_approx_kl": float(update_stats["old_approx_kl"].detach().cpu().item()),
                "losses/approx_kl": float(update_stats["approx_kl"].detach().cpu().item()),
                "losses/clipfrac": float(update_stats["clipfrac"].detach().cpu().item()),
                "losses/critic_clipfrac": float(update_stats["critic_clipfrac"].detach().cpu().item()),
                "losses/grad_norm": float(update_stats["grad_norm"].detach().cpu().item()),
                "rollout/return_mean": float(returns.mean().detach().cpu().item()),
                "rollout/value_mean": float(values_buf[:-1].mean().detach().cpu().item()),
                "rollout/gae_return_mean": float(gae_returns.mean().detach().cpu().item()),
                "rollout/gae_advantage_mean": float(b_gae_advantages.mean().detach().cpu().item()),
                "rollout/raw_advantage_mean": float(b_advantages.mean().detach().cpu().item()),
            }

            progress.set_description(
                f"SPS: {speed:4.1f}, return: {avg_return:7.2f}, "
                f"critic loss: {float(update_stats['v_loss']):.3f}"
            )

            for key, value in logs.items():
                if key != "global_step":
                    writer.add_scalar(key, value, global_step)

            if wandb is not None:
                wandb.log(logs, step=global_step)

    envs.close()
    writer.close()
    if wandb is not None:
        wandb.log(
            {"global_step": global_step, "charts/final_global_step": global_step},
            step=global_step,
        )
        wandb.finish()


if __name__ == "__main__":
    main()
