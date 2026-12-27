"""Modèle PPO end-to-end rl_robot (Actor/Critic séparés, LayerNorm + ELU, RunningNorm)."""

import math
import torch
import torch.nn as nn
from torch.distributions import Normal


def init_layer(layer, std=2 ** 0.5, bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class RunningNorm(nn.Module):
    """Normalisation en ligne (algorithme de Welford) sur les observations continues."""

    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = float(clip)

    @torch.no_grad()
    def update(self, x):
        if x.numel() == 0:
            return
        x = x.reshape(-1, x.shape[-1]).float()
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def normalize(self, x):
        out = (x - self.mean) / torch.sqrt(self.var + 1e-8)
        return torch.clamp(out, -self.clip, self.clip)


class RobotPolicy(nn.Module):
    """Politique unique end-to-end (actions continues PD) avec critique séparé."""

    LOG_STD_MIN = -2.2
    LOG_STD_MAX = 0.3

    def __init__(self, state_dim=56, action_dim=8, hidden_dims=(256, 256, 128)):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(v) for v in hidden_dims)
        h1, h2, h3 = self.hidden_dims
        self.obs_norm = RunningNorm(self.state_dim)

        self.actor_net = nn.Sequential(
            init_layer(nn.Linear(self.state_dim, h1)),
            nn.LayerNorm(h1),
            nn.ELU(),
            init_layer(nn.Linear(h1, h2)),
            nn.ELU(),
            init_layer(nn.Linear(h2, h3)),
            nn.ELU(),
            init_layer(nn.Linear(h3, self.action_dim), std=0.05),
        )
        self.actor_log_std = nn.Parameter(torch.full((1, self.action_dim), -0.5))

        self.critic_net = nn.Sequential(
            init_layer(nn.Linear(self.state_dim, h1)),
            nn.LayerNorm(h1),
            nn.ELU(),
            init_layer(nn.Linear(h1, h2)),
            nn.ELU(),
            init_layer(nn.Linear(h2, h3)),
            nn.ELU(),
            init_layer(nn.Linear(h3, 1), std=1.0),
        )

    def _dist_and_value(self, norm_obs):
        mean = self.actor_net(norm_obs)
        log_std = torch.clamp(self.actor_log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std).expand_as(mean)
        return Normal(mean, std), self.critic_net(norm_obs).squeeze(-1)

    @staticmethod
    def _squash_log_prob(dist, raw_a):
        u = torch.tanh(raw_a)
        log_det = torch.log(torch.clamp(1.0 - u.pow(2), min=1e-6)).sum(dim=-1)
        return u, dist.log_prob(raw_a).sum(dim=-1) - log_det

    @staticmethod
    def _unsquash_log_prob(dist, u):
        u_safe = torch.clamp(u, -1.0 + 1e-6, 1.0 - 1e-6)
        raw_a = 0.5 * (torch.log1p(u_safe) - torch.log1p(-u_safe))
        log_det = torch.log(torch.clamp(1.0 - u_safe.pow(2), min=1e-6)).sum(dim=-1)
        lp = dist.log_prob(raw_a).sum(dim=-1) - log_det
        ent = dist.entropy().sum(dim=-1)
        reg = raw_a.pow(2).mean(dim=-1)
        return lp, ent, reg

    def get_action_and_value(self, obs, deterministic=False, update_norm=False):
        if update_norm:
            self.obs_norm.update(obs)
        norm_obs = self.obs_norm.normalize(obs)
        dist, value = self._dist_and_value(norm_obs)
        if deterministic:
            u = torch.tanh(dist.mean)
            lp, _, _ = self._unsquash_log_prob(dist, u)
            ent = dist.entropy().sum(dim=-1)
            return u, lp, ent, value
        raw_a = dist.sample()
        u, lp = self._squash_log_prob(dist, raw_a)
        ent = dist.entropy().sum(dim=-1)
        return u, lp, ent, value

    def evaluate_actions(self, obs, actions):
        norm_obs = self.obs_norm.normalize(obs)
        dist, value = self._dist_and_value(norm_obs)
        lp, ent, reg = self._unsquash_log_prob(dist, actions)
        return lp, ent, value, reg

    def load_compatible_state_dict(self, sd):
        """Charge un checkpoint exact ou étend sans perte (zero-init) une entrée plus petite (ex. 50D -> 56D)."""
        sd_dim = int(sd["obs_norm.mean"].shape[0])
        if sd_dim == self.state_dim:
            self.load_state_dict(sd)
            return None
        if sd_dim > self.state_dim:
            raise ValueError(f"Dimension checkpoint ({sd_dim}) > modèle ({self.state_dim})")

        cur = self.state_dict()
        for k, v in sd.items():
            if k in ("obs_norm.mean", "obs_norm.var"):
                t = cur[k].clone()
                t[:sd_dim] = v.to(t.dtype)
                cur[k] = t
            elif k in ("actor_net.0.weight", "critic_net.0.weight"):
                t = torch.zeros_like(cur[k])
                t[:, :sd_dim] = v.to(t.dtype)
                cur[k] = t
            else:
                cur[k] = v.to(cur[k].dtype)
        self.load_state_dict(cur)
        return sd_dim
