"""Closed-loop action chunk VAE with a learned board-conditioned prior."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal, kl_divergence


class SkillVAE(nn.Module):
    """Encode one hider's H actions and decode from the current board and z."""

    def __init__(
        self,
        n_channels,
        vector_size,
        n_actions,
        horizon=8,
        z_dim=8,
        hidden=256,
        latent="gaussian",
        fsq_levels=(5, 5, 5),
    ):
        super().__init__()
        if latent not in ("fsq", "gaussian"):
            raise ValueError("Expected fsq or gaussian")
        self.latent = latent
        self.n_actions = n_actions
        self.horizon = horizon
        if latent == "fsq":
            if not fsq_levels or any(level < 3 or level % 2 != 1 for level in fsq_levels):
                raise ValueError("FSQ levels must be odd integers >= 3")
            z_dim = len(fsq_levels)
            self.n_codes = math.prod(fsq_levels)
            levels = torch.tensor(fsq_levels, dtype=torch.long)
            self.register_buffer("levels", levels)
            self.register_buffer("basis", levels.cumprod(0) // levels)
            self.register_buffer("scale", levels // 2)
        self.z_dim = z_dim
        self.config = dict(
            n_channels=n_channels,
            vector_size=vector_size,
            n_actions=n_actions,
            horizon=horizon,
            z_dim=z_dim,
            hidden=hidden,
            latent=latent,
            fsq_levels=tuple(fsq_levels),
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(n_channels, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, hidden),
            nn.ReLU(),
        )
        features = hidden + vector_size
        self.gru = nn.GRU(features + n_actions, hidden, batch_first=True)
        self.posterior_head = nn.Linear(hidden, z_dim if latent == "fsq" else 2 * z_dim)
        self.prior_head = nn.Sequential(
            nn.Linear(features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.n_codes if latent == "fsq" else 2 * z_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(features + z_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_actions)
        )

    def _features(self, grid, vector):
        x = self.encoder(grid.reshape(-1, *grid.shape[-3:]))
        return torch.cat([x.reshape(*vector.shape[:-1], -1), vector], -1)

    def code_index(self, z):
        """Mixed-radix indices (B,), first dimension least significant."""
        digits = (z * self.scale).round().long() + self.scale
        return (digits * self.basis).sum(-1)

    def code_vector(self, index):
        """Map indices (B,) to normalized codes (B, z_dim)."""
        digits = (index[..., None] // self.basis) % self.levels
        return (digits - self.scale) / self.scale

    @staticmethod
    def _gaussian(output):
        mu, log_std = output.chunk(2, -1)
        return mu, log_std.clamp(-8, 4)

    def _posterior(self, x, actions):
        inputs = torch.cat([x, F.one_hot(actions, self.n_actions).float()], -1)
        _, state = self.gru(inputs)
        h = self.posterior_head(state[0])
        if self.latent == "gaussian":
            return self._gaussian(h)
        value = h.tanh() * self.scale
        return (value.round().detach() + (value - value.detach())) / self.scale

    def posterior(self, grid, vector, actions):
        """Return Gaussian (mean, log_std) or straight-through FSQ codes (B, D)."""
        return self._posterior(self._features(grid, vector), actions)

    def _prior(self, x):
        out = self.prior_head(x.detach())
        return out if self.latent == "fsq" else self._gaussian(out)

    def prior(self, grid0, vector0):
        """Return Gaussian (mean, log_std) or categorical logits (B, n_codes)."""
        return self._prior(self._features(grid0, vector0))

    @torch.no_grad()
    def prior_sample(self, grid0, vector0, temperature=1.0):
        p = self.prior(grid0, vector0)
        if self.latent == "fsq":
            if temperature == 0:
                return self.code_vector(p.argmax(-1))
            return self.code_vector(torch.multinomial((p / temperature).softmax(-1), 1).squeeze(-1))
        mu, log_std = p
        return mu + temperature * log_std.exp() * torch.randn_like(mu)

    def decode(self, grid_t, vector_t, z):
        """One step of action logits (B, n_actions)."""
        return self.decoder(torch.cat([self._features(grid_t, vector_t), z], -1))

    def _chunk_logits(self, x, z):
        return self.decoder(torch.cat([x, z[:, None].expand(-1, x.size(1), -1)], -1))

    def loss(self, grid, vector, actions, beta=0.01):
        """Scalar losses and action accuracy for (B, H) chunks. KL is unscaled."""
        x = self._features(grid, vector)
        q = self._posterior(x, actions)
        p = self._prior(x[:, 0])
        if self.latent == "fsq":
            z = q
            prior = F.cross_entropy(p, self.code_index(z.detach()))
            terms = {"prior_ce": prior}
            regularizer = prior
        else:
            mu, log_std = q
            dist = Normal(mu, log_std.exp())
            z = dist.rsample()
            kl = (
                kl_divergence(dist, Normal(torch.zeros_like(mu), torch.ones_like(mu)))
                .sum(-1)
                .mean()
            )
            target = Normal(mu.detach(), log_std.detach().exp())
            prior = kl_divergence(target, Normal(p[0], p[1].exp())).sum(-1).mean()
            terms = {"kl": kl, "prior_kl": prior}
            regularizer = beta * kl + prior
        logits = self._chunk_logits(x, z)
        recon = F.cross_entropy(logits.flatten(0, 1), actions.flatten())
        acc = (logits.argmax(-1) == actions).float().mean()
        return dict(loss=recon + regularizer, recon=recon, accuracy=acc, **terms)

    @torch.no_grad()
    def accuracy(self, grid, vector, actions, mode):
        """Fraction of correct actions for a deterministic choice of z."""
        x = self._features(grid, vector)
        if mode == "zero":
            z = x.new_zeros(len(x), self.z_dim)
        elif mode == "posterior_mean":
            q = self._posterior(x, actions)
            z = q if self.latent == "fsq" else q[0]
        elif mode == "prior_mean":
            p = self._prior(x[:, 0])
            z = self.code_vector(p.argmax(-1)) if self.latent == "fsq" else p[0]
        else:
            raise ValueError(f"Unknown mode {mode}")
        return (self._chunk_logits(x, z).argmax(-1) == actions).float().mean().item()

    @torch.no_grad()
    def code_usage(self, grid, vector, actions):
        """Distinct FSQ codes and empirical perplexity in this batch."""
        index = self.code_index(self.posterior(grid, vector, actions))
        counts = index.unique(return_counts=True)[1]
        probs = counts / len(index)
        return dict(n_used=len(counts), perplexity=(-(probs * probs.log()).sum()).exp().item())

    def save(self, path):
        torch.save(dict(config=self.config, state=self.state_dict()), path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model = cls(**checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["state"])
        return model
